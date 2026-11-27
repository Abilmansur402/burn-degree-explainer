"""Burn degree ensemble with every intermediate step kept, for predict.py, the notebook and the app.

Pipeline for one photo:
  1. resize to 378x378, pixels to [-1, 1]
  2. cut into 27x27 = 729 patches of 14x14x3 = 588 numbers
  3. patch embedding (Linear 588 -> 1152) + position embedding
  4. Moondream 2 vision encoder (SigLIP ViT, 27 blocks). Blocks 1-23 are frozen and shared by the
     three models, so they run once; blocks 24-27 and the final LayerNorm differ per model.
  5. mean over the 729 patch vectors -> one 1152-number vector per model
  6. head: LayerNorm -> Linear 1152 -> 3 logits; softmax -> probabilities
  7. ensemble: average of the three models' probabilities
  8. decisions: most likely degree, cautious rule (expected cost), conformal set with a coverage guarantee
  9. explanation: patch contribution maps, attention maps, most similar labelled photos

Research prototype, not a medical device.
"""
import copy, json, os, sys, time
from pathlib import Path

def _moondream_cached():
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache("vikhyatk/moondream2", "config.json", revision="2025-06-21"), str)
    except Exception:
        return False


if _moondream_cached():                    # work offline once Moondream 2 is downloaded; first run downloads it
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
SIZE, PATCH, GRID, N_TAIL = 378, 14, 27, 4
DEGREES = [1, 2, 3]
REVISION = "2025-06-21"
SHOW_BLOCKS = (0, 8, 17, 22)   # attention maps shown for blocks 1, 9, 18, 23 (shared part)


def to_input(pil):
    """PIL -> (uint8 378x378x3, float tensor 3x378x378 in [-1, 1]). Same as training: plain resize, no crop."""
    im = ImageOps.exif_transpose(pil).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    u8 = np.array(im)
    return u8, torch.from_numpy(u8).permute(2, 0, 1).float().div(127.5).sub(1)


def layer_norm(x, ln):
    return F.layer_norm(x, ln.bias.shape, ln.weight, ln.bias)


def block_forward(x, b, n_heads, want_attn=False):
    """One ViT block, written out as in Moondream's vision_encoder: x + attn(LN1 x), then x + mlp(LN2 x)."""
    B, N, D = x.shape
    h = layer_norm(x, b["ln1"])
    q, k, v = [t.view(B, N, n_heads, D // n_heads).transpose(1, 2) for t in b["attn"]["qkv"](h).chunk(3, -1)]
    out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
    att = None
    if want_attn:
        att = ((q.float() @ k.float().transpose(-1, -2)) / (D // n_heads) ** 0.5).softmax(-1).mean(1)  # B x N x N, mean over heads
    x = x + b["attn"]["proj"](out)
    x = x + b["mlp"]["fc2"](F.gelu(b["mlp"]["fc1"](layer_norm(x, b["ln2"])), approximate="tanh"))
    return x, att


class Member(nn.Module):
    """The part that differs between the three models: last 4 blocks, final LayerNorm, head."""

    def __init__(self, vision, enc_dim, state):
        super().__init__()
        n = len(vision["blocks"])
        self.blocks = copy.deepcopy(vision["blocks"][n - N_TAIL:])
        self.post_ln = copy.deepcopy(vision["post_ln"])
        self.head = nn.Sequential(nn.LayerNorm(enc_dim), nn.Dropout(0.3), nn.Linear(enc_dim, 3))
        mapped = {}
        for k, v in state.items():
            if k.startswith("vision.blocks."):
                i, rest = k[len("vision.blocks."):].split(".", 1)
                mapped[f"blocks.{int(i) - (n - N_TAIL)}.{rest}"] = v
            elif k.startswith("vision.post_ln."):
                mapped[k[len("vision."):]] = v
            elif k.startswith("head."):
                mapped[k] = v
        self.load_state_dict(mapped, strict=True)


class BurnEnsemble:
    def __init__(self, root=ROOT, device=None, members=(0, 1, 2)):
        from transformers import AutoModelForCausalLM
        self.root = Path(root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        t = time.time()
        model = AutoModelForCausalLM.from_pretrained("vikhyatk/moondream2", revision=REVISION, trust_remote_code=True,
                                                     dtype=torch.bfloat16, device_map={"": self.device}).model
        self.vision, self.cfg = model.vision.float(), model.config.vision
        del model
        self.vision.requires_grad_(False)
        self.members, self.member_info = [], []
        for m in members:
            ck = torch.load(self.root / "models" / "ensemble" / f"m{m}.pt", map_location="cpu", weights_only=False)
            assert ck["revision"] == REVISION and ck["classes"] == DEGREES
            self.members.append(Member(self.vision, self.cfg.enc_dim, ck["state"]).to(self.device).eval().requires_grad_(False))
            self.member_info.append({k: v for k, v in ck.get("info", {}).items() if k != "val_idx"})
        self.shared = self.vision["blocks"][:len(self.vision["blocks"]) - N_TAIL]
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.calib = json.loads((self.root / "models" / "ensemble" / "calibration.json").read_text(encoding="utf-8"))
        ref = np.load(self.root / "models" / "ensemble" / "reference.npz", allow_pickle=True)
        self.ref_y, self.ref_group, self.ref_path, self.ref_source = ref["y"], ref["group"], ref["path"], ref["source"]
        f = torch.from_numpy(ref["feats"][list(members)].astype(np.float32))
        self.ref_feats = F.normalize(f, dim=-1).to(self.device)                       # M x N x 1152
        sims = torch.einsum("mnd,mkd->nk", self.ref_feats, self.ref_feats) / len(members)
        same = torch.as_tensor(self.ref_group[:, None] == self.ref_group[None, :], device=self.device)
        self.ref_nn_sim = sims.masked_fill(same, -1).max(1).values.cpu().numpy()     # each labelled photo's closest other photo
        self.loc = None
        loc_file = self.root / "models" / "ensemble" / "burn_locator.pt"
        if loc_file.exists():                                                         # scripts/train_burn_locator.py
            lc = torch.load(loc_file, map_location="cpu", weights_only=False)
            self.loc = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in lc.items()}
        self.load_seconds = time.time() - t

    @torch.no_grad()
    def burn_map(self, tok):
        """tok: 729 x 1152 output of the locator's frozen block -> 27 x 27 probability that each patch shows burn."""
        L = self.loc
        with torch.autocast(self.device, enabled=False):          # float32, as in training
            p = torch.sigmoid(((tok.float() - L["mu"]) / L["sd"]) @ L["w"].float() + L["b"].float()).reshape(1, 1, GRID, GRID)
            return F.avg_pool2d(p, 3, 1, 1, count_include_pad=False)[0, 0].float().cpu().numpy()

    def burn_regions(self, prob, pil, contrib, max_regions=4, margin=0.08):
        """Connected burn areas above the locator threshold -> boxes on the original photo, crops, evidence share."""
        from scipy import ndimage
        mask = prob >= self.loc["threshold"]
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        W, H = pil.size
        pos = np.clip(contrib, 0, None)
        regions = []
        for k in range(1, n + 1):
            r = lab == k
            if r.sum() < 3:
                continue
            ys, xs = np.nonzero(r)
            x0, x1, y0, y1 = xs.min() / GRID, (xs.max() + 1) / GRID, ys.min() / GRID, (ys.max() + 1) / GRID
            mx, my = (x1 - x0) * margin + 0.01, (y1 - y0) * margin + 0.01
            box = [max(0, x0 - mx), max(0, y0 - my), min(1, x1 + mx), min(1, y1 + my)]
            px = [int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)]
            regions.append(dict(box=box, box_px=px, n_patches=int(r.sum()), area=float(r.mean()),
                                mean_prob=float(prob[r].mean()), max_prob=float(prob[r].max()),
                                evidence=float(pos[r].sum() / max(pos.sum(), 1e-9)), crop=pil.crop(px), mask=r))
        regions.sort(key=lambda d: -d["mean_prob"] * d["n_patches"])
        return mask, regions[:max_regions]

    def autocast(self):
        return torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda")

    # ---------- fast path (predict.py) ----------
    @torch.no_grad()
    def predict_batch(self, x):
        """x: B x 3 x 378 x 378 in [-1, 1]. Returns member probabilities M x B x 3 and pooled features M x B x 1152."""
        x = x.to(self.device)
        with self.autocast():
            h = self.vision["patch_emb"](self._patches(x)) + self.vision.pos_emb
            for b in self.shared:
                h, _ = block_forward(h, b, self.cfg.enc_n_heads)
            probs, feats = [], []
            for m in self.members:
                t = h
                for b in m.blocks:
                    t, _ = block_forward(t, b, self.cfg.enc_n_heads)
                f = layer_norm(t, m.post_ln).mean(1).float()
                feats.append(f)
                probs.append(m.head(f).float().softmax(-1))
        return torch.stack(probs).cpu().numpy(), torch.stack(feats)

    @staticmethod
    def _patches(x):
        B, C, H, W = x.shape
        return x.reshape(B, C, H // PATCH, PATCH, W // PATCH, PATCH).permute(0, 2, 4, 1, 3, 5).reshape(B, GRID * GRID, C * PATCH * PATCH)

    def decide(self, p_ens, alpha=0.10, rule="standard"):
        """Decisions from ensemble probabilities (vector of 3)."""
        C = np.array(self.calib["costs"][rule]["C"], float)
        q = self.calib["conformal"][f"{alpha:.2f}"]["q_hat"]
        exp_cost = p_ens @ C
        in_set = (1 - p_ens) <= q
        return dict(argmax=int(p_ens.argmax()), rule=rule, expected_cost=exp_cost, rule_choice=int(exp_cost.argmin()),
                    alpha=alpha, q_hat=q, set=[DEGREES[i] for i in np.nonzero(in_set)[0]], nonconformity=1 - p_ens)

    def similar(self, feats, k=6):
        """feats: M x B x 1152 pooled. Mean cosine similarity over models to every labelled photo."""
        s = torch.einsum("mbd,mnd->bn", F.normalize(feats.float(), dim=-1), self.ref_feats) / len(self.members)
        top = s.topk(k, dim=1)
        best = s.max(1).values.cpu().numpy()
        pct = (self.ref_nn_sim[None, :] <= best[:, None]).mean(1)
        return top.values.cpu().numpy(), top.indices.cpu().numpy(), best, pct, s.cpu().numpy()

    # ---------- full path with every step (notebook, app) ----------
    def analyze(self, pil, alpha=0.10, rule="standard", k_similar=8):
        T, t0 = {}, time.perf_counter()

        def tick(name):
            nonlocal t0
            if self.device == "cuda":
                torch.cuda.synchronize()
            T[name] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()

        a = dict(original_size=pil.size, device=self.device,
                 device_name=torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU")
        u8, x = to_input(pil)
        a["resized"], a["x"] = u8, x.numpy()
        tick("1. Подготовка снимка")

        with torch.no_grad(), self.autocast():
            xb = x[None].to(self.device)
            patches = self._patches(xb)
            a["patches"] = patches[0].float().cpu().numpy()                       # 729 x 588
            emb = self.vision["patch_emb"](patches)
            h = emb + self.vision.pos_emb
            a["emb_norm"] = emb[0].float().norm(dim=-1).cpu().numpy().reshape(GRID, GRID)
            tick("2–3. Патчи и эмбеддинг")
            shared_update, shared_norm, attn, shared_tok = [], {}, {}, {}
            for i, b in enumerate(self.shared):
                prev = h
                h, att = block_forward(h, b, self.cfg.enc_n_heads, want_attn=i in SHOW_BLOCKS)
                shared_update.append(float(((h - prev).float().norm(dim=-1) / prev.float().norm(dim=-1)).mean()))
                if att is not None:
                    attn[i] = att[0].mean(0).cpu().numpy().reshape(GRID, GRID)   # attention each patch receives
                    shared_norm[i] = h[0].float().norm(dim=-1).cpu().numpy().reshape(GRID, GRID)
                    shared_tok[i] = h[0].float().cpu().numpy().astype(np.float16)
                if self.loc is not None and i == self.loc["block"]:
                    a["burn_prob"] = self.burn_map(h[0])
            tick("4a. Общие блоки 1–23")
            mem = []
            for m in self.members:
                t, upd = h, []
                for j, b in enumerate(m.blocks):
                    prev = t
                    t, att = block_forward(t, b, self.cfg.enc_n_heads, want_attn=j == N_TAIL - 1)
                    upd.append(float(((t - prev).float().norm(dim=-1) / prev.float().norm(dim=-1)).mean()))
                tokens = layer_norm(t, m.post_ln)[0].float()                    # 729 x 1152
                mem.append(dict(tokens=tokens, update=upd, attn_last=att[0].mean(0).cpu().numpy().reshape(GRID, GRID)))
            tick("4b. Свои блоки 24–27 (×3 модели)")

        a["shared_update"], a["shared_attn"], a["shared_norm"] = shared_update, attn, shared_norm
        a["shared_tokens"] = shared_tok
        members = []
        for m, d in zip(self.members, mem):
            tok = d["tokens"]
            f = tok.mean(0)
            ln, lin = m.head[0], m.head[2]
            z = layer_norm(f, ln)
            logits = lin(z)
            p = logits.softmax(-1)
            # Exact patch decomposition of the logits. f = mean_i t_i, and centring is linear, so
            #   LN(f) = gamma * mean_i (t_i - mean(t_i)) / sigma(f) + beta
            #   logit_c = sum_i [W_c . (gamma * (t_i - mean(t_i))) / (sigma * N)] + (W_c . beta + b_c)
            # The 729 patch terms plus the constant add up to the logit exactly (sigma is one number per photo).
            sigma = torch.sqrt(f.var(unbiased=False) + ln.eps)
            per_patch = ((tok - tok.mean(-1, keepdim=True)) * ln.weight) @ lin.weight.T / (sigma * tok.shape[0])  # 729 x 3
            const = lin.weight @ ln.bias + lin.bias                                                          # 3
            margin = lambda v: v - (v.sum(-1, keepdim=True) - v) / 2        # class c minus the mean of the other two
            maps = margin(per_patch).T.reshape(3, GRID, GRID)
            terms = (lin.weight * z[None, :]).detach().cpu().numpy()             # 3 x 1152, logit_c = sum_j terms[c, j] + bias_c
            members.append(dict(pooled=f.cpu().numpy(), z=z.detach().cpu().numpy(), logits=logits.detach().cpu().numpy(),
                                probs=p.detach().cpu().numpy(), bias=lin.bias.detach().cpu().numpy(), terms=terms,
                                contrib=maps.cpu().numpy(), contrib_const=margin(const).cpu().numpy(),
                                patch_logits=per_patch.T.reshape(3, GRID, GRID).cpu().numpy(), logit_const=const.cpu().numpy(),
                                update=d["update"], attn_last=d["attn_last"],
                                tokens=tok.cpu().numpy().astype(np.float16)))
        a["members"] = members
        tick("5–6. Усреднение и голова (×3)")

        P = np.stack([m["probs"] for m in members])
        a["probs_ens"] = P.mean(0)
        a["probs_std"] = P.std(0)
        a["contrib_ens"] = np.mean([m["contrib"] for m in members], 0)
        a["decision"] = self.decide(a["probs_ens"], alpha, rule)
        a["decision_cautious"] = self.decide(a["probs_ens"], alpha, "cautious")
        a["sets"] = {al: self.decide(a["probs_ens"], al)["set"] for al in (0.10, 0.05)}
        tick("7–8. Ансамбль и решение")

        if "burn_prob" in a:
            orig = ImageOps.exif_transpose(pil).convert("RGB")
            pmap = a["burn_prob"]
            a["burn_mask"], a["burn_regions"] = self.burn_regions(pmap, orig, a["contrib_ens"][a["decision"]["argmax"]])
            a["burn_score"] = float(np.sort(pmap.ravel())[-36:].mean())          # same image-level score as in training check
            a["burn_found"] = a["burn_score"] >= self.loc.get("image_threshold", self.loc["threshold"]) and bool(a["burn_regions"])
            pos = np.clip(a["contrib_ens"][a["decision"]["argmax"]], 0, None)
            a["evidence_in_burn"] = float(pos[a["burn_mask"]].sum() / max(pos.sum(), 1e-9))
            a["burn_area"] = float(a["burn_mask"].mean())
            a["locator"] = {k: self.loc[k] for k in ("block", "threshold", "image_threshold", "cv")}
            tick("Поиск участка ожога")

        feats = torch.stack([torch.from_numpy(m["pooled"]) for m in members])[:, None].to(self.device)
        _, _, best, pct, s_all = self.similar(feats, 1)
        s = s_all[0]
        ref = lambda i: dict(path=str(self.root / self.ref_path[i]), degree=int(self.ref_y[i]) + 1, sim=float(s[i]),
                             source=str(self.ref_source[i]), rank=int((s > s[i]).sum()) + 1)
        picked, seen = [], set()
        for i in np.argsort(-s):                   # nearest neighbours, one per look-alike group
            if self.ref_group[i] not in seen:
                seen.add(self.ref_group[i])
                picked.append(int(i))
            if len(picked) == k_similar:
                break
        a["similar"] = [ref(i) for i in picked]
        import imagehash                           # same copy test as the dataset dedup: pHash Hamming <= 4
        h_in = imagehash.phash(ImageOps.exif_transpose(pil).convert("RGB"))
        for sm in a["similar"]:
            with Image.open(sm["path"]) as im:
                sm["phash_dist"] = int(h_in - imagehash.phash(im.convert("RGB")))
            sm["copy"] = sm["phash_dist"] <= 4
        a["similar_by_degree"] = [ref(int(np.flatnonzero(self.ref_y == d)[s[self.ref_y == d].argmax()])) for d in range(3)]
        nb_y = self.ref_y[picked]
        a["knn_vote"] = np.bincount(nb_y, minlength=3) / len(nb_y)
        a["n_reference"] = int(len(s))
        a["typicality"] = dict(best_sim=float(best[0]), percentile=float(pct[0]),
                               ref_p1=float(np.percentile(self.ref_nn_sim, 1)), ref_median=float(np.median(self.ref_nn_sim)))
        tick("9. Похожие снимки из обучения")
        a["timings_ms"] = T
        a["warnings"] = self.warnings(a)
        return a

    def warnings(self, a):
        w = []
        if "burn_found" in a and not a["burn_found"]:
            w.append("Детектор не нашёл на снимке участка, похожего на ожог. Возможно, это не ожог: степень ниже всё равно "
                     "посчитана, но доверять ей нельзя.")
        ty = a["typicality"]
        if ty["best_sim"] < ty["ref_p1"]:
            w.append("Снимок сильно отличается от всех обучающих (похожесть ниже, чем у 99% обучающих снимков). "
                     "Возможно, на нём нет ожога или он снят совсем иначе: ответу доверять нельзя.")
        elif ty["percentile"] < 0.05:
            w.append("Снимок мало похож на обучающие: ответ менее надёжен, чем обычно.")
        if len(a["sets"][0.10]) > 1:
            w.append(f"Модель колеблется: с гарантией 90% степень входит в {{{', '.join(map(str, a['sets'][0.10]))}}}.")
        if a["decision_cautious"]["rule_choice"] != a["decision"]["argmax"]:
            w.append(f"Осторожное правило выбирает {DEGREES[a['decision_cautious']['rule_choice']]} степень вместо "
                     f"{DEGREES[a['decision']['argmax']]}: цена занижения высокая.")
        votes = {int(m["probs"].argmax()) for m in a["members"]}
        if len(votes) > 1:
            w.append("Три модели ансамбля не согласны между собой.")
        return w
