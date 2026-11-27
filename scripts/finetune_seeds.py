"""Repeat the chosen fine-tuning (top4_blocks) on three outer splits and keep everything per image.

Training code matches scripts/finetune.py. Added on top of it, all on images outside training:
  - logits on the outer test fold and on the inner validation split, for calibration
  - logits on edited copies of the test images (scripts/variants.py)
  - a 27x27 map per test image showing which patches pushed towards the predicted class
A last run trains on images present in Skin Burn Dataset only and also tests on images outside it.

  python scripts/finetune_seeds.py .           full run, resumes finished parts
  python scripts/finetune_seeds.py . --smoke   one fold, two epochs
  python scripts/finetune_seeds.py . --occlusion   occlusion maps for two folds, after the full run
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import splits
import variants

splits.tqdm = lambda x, **k: x

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--occlusion", action="store_true", help="retrain folds 0 and 1 of split 0 and write occlusion maps")
args = ap.parse_args()
ROOT = Path(args.root)
OUT = ROOT / "results" / ("finetune_seeds_smoke" if args.smoke else "finetune_seeds")
OUT.mkdir(exist_ok=True)
SIZE, BATCH, N_BLOCKS = 378, 32, 4
MAX_EPOCHS = 2 if args.smoke else 40
PATIENCE, MIN_DELTA = 6, 0.005
HEAD_LR, ENC_LR = 1e-3, 1e-5
SEEDS = (0,) if args.smoke else (0, 1, 2)


def load_vision():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).model
    encoder = sys.modules[type(model).__module__].vision_encoder
    vision, cfg = model.vision.float(), model.config.vision
    del model
    torch.cuda.empty_cache()
    return vision, cfg, encoder


class Net(nn.Module):
    def __init__(self, vision, cfg, encoder):
        super().__init__()
        self.vision, self.cfg, self.encoder = vision, cfg, encoder
        self.head = nn.Sequential(nn.LayerNorm(cfg.enc_dim), nn.Dropout(0.3), nn.Linear(cfg.enc_dim, 3))
        vision.requires_grad_(False)
        vision.blocks[-N_BLOCKS:].requires_grad_(True)
        vision.post_ln.requires_grad_(True)

    def tokens(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.encoder(x, self.vision, self.cfg)

    def forward(self, x):
        return self.head(self.tokens(x).mean(1).float())


def augment(x):
    b = x.shape[0]
    r = lambda lo, hi: torch.empty(b, device=x.device).uniform_(lo, hi)
    ang, s = r(-15, 15).deg2rad(), r(0.85, 1.15)
    flip = torch.where(torch.rand(b, device=x.device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = ang.cos() * s * flip, -ang.sin() * s
    theta[:, 1, 0], theta[:, 1, 1] = ang.sin() * s * flip, ang.cos() * s
    theta[:, 0, 2], theta[:, 1, 2] = r(-0.08, 0.08), r(-0.08, 0.08)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      padding_mode="reflection", align_corners=False)
    return (x * r(0.9, 1.1)[:, None, None, None]).clamp(-1, 1)


def as_input(imgs, idx):
    return imgs[idx].float().div_(127.5).sub_(1)


@torch.no_grad()
def predict(net, imgs, idx):
    net.eval()
    return torch.cat([net(as_input(imgs, idx[i:i + 64])) for i in range(0, len(idx), 64)])


def token_maps(net, imgs, idx):
    """Each patch's share of (predicted logit minus the mean of the other two), through the pooled head."""
    net.eval()
    out = []
    for i in range(0, len(idx), 32):
        with torch.no_grad():
            tok = net.tokens(as_input(imgs, idx[i:i + 32])).float()
        f = tok.mean(1).requires_grad_(True)
        logits = net.head(f)
        top = logits.argmax(1, keepdim=True)
        chosen = logits.gather(1, top).squeeze(1)
        score = chosen - (logits.sum(1) - chosen) / 2
        g, = torch.autograd.grad(score.sum(), f)
        out.append((tok * g[:, None, :]).sum(-1).half().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def occlusion_map(net, imgs, i, win=54, stride=27):
    """Paint one window at a time and record how far the answer's margin falls. Returns a 13x13 map."""
    net.eval()
    x = as_input(imgs, torch.as_tensor([i], device="cuda"))[0]
    fill = x.mean((1, 2))[:, None, None]
    margin = lambda l, c: l[:, c] - (l.sum(1) - l[:, c]) / 2
    base = net(x[None])
    c = int(base.argmax(1))
    pos = range(0, SIZE - win + 1, stride)
    batch = x[None].repeat(len(pos) ** 2, 1, 1, 1)
    for k, (r, q) in enumerate((r, q) for r in pos for q in pos):
        batch[k, :, r:r + win, q:q + win] = fill
    logits = torch.cat([net(batch[j:j + 64]) for j in range(0, len(batch), 64)])
    return (margin(base, c) - margin(logits, c)).float().cpu().numpy().reshape(len(pos), len(pos))


def train_run(net, imgs, y, tr, va, tag, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr].cpu().numpy(), minlength=3)), dtype=torch.float32, device="cuda")
    opt = torch.optim.AdamW([{"params": net.head.parameters(), "lr": HEAD_LR},
                             {"params": [p for p in net.vision.parameters() if p.requires_grad], "lr": ENC_LR}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2, threshold=MIN_DELTA, threshold_mode="abs")
    trainable = {k: v for k, v in net.named_parameters() if v.requires_grad}
    best, best_loss, best_epoch, wait, history = None, float("inf"), 0, 0, []
    probe = rng.choice(tr, min(len(va), len(tr)), replace=False)
    t_idx = torch.as_tensor(tr, device="cuda")
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        perm = t_idx[torch.randperm(len(t_idx), device="cuda")]
        for i in range(0, len(perm) - 1, BATCH):
            b = perm[i:i + BATCH]
            loss = F.cross_entropy(net(augment(as_input(imgs, b))), y[b], weight=w, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            opt.step()
        v_idx, p_idx = torch.as_tensor(va, device="cuda"), torch.as_tensor(probe, device="cuda")
        v_logits, p_logits = predict(net, imgs, v_idx), predict(net, imgs, p_idx)
        v_loss = F.cross_entropy(v_logits, y[v_idx], weight=w).item()
        p_loss = F.cross_entropy(p_logits, y[p_idx], weight=w).item()
        v_bal = balanced_accuracy_score(y[v_idx].cpu(), v_logits.argmax(1).cpu())
        sched.step(v_loss)
        history.append(dict(tag=tag, epoch=epoch, train_loss=p_loss, val_loss=v_loss, val_bal=v_bal))
        print(f"{tag} ep{epoch:02d} train {p_loss:.3f} val {v_loss:.3f} val_bal {v_bal:.3f}", flush=True)
        if v_loss < best_loss - MIN_DELTA:
            best_loss, best_epoch, wait = v_loss, epoch, 0
            best = {k: v.detach().clone() for k, v in trainable.items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"{tag} early stop at ep{epoch}, best ep{best_epoch}", flush=True)
                break
    for k, v in trainable.items():
        v.data.copy_(best[k])
    return dict(tag=tag, best_epoch=best_epoch, stopped_epoch=history[-1]["epoch"], best_val_loss=best_loss), history


def split_inner(y, g, tr, seed):
    a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(tr, y[tr], g[tr]))
    return tr[a], tr[b]


def to_u8(im):
    return torch.from_numpy(np.array(im.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))).permute(2, 0, 1)


ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
ev["path"] = ev.path.str.replace("\\", "/", regex=False)
g_all = splits.loose_groups(ev.path)
mask = (ev.degree > 0).to_numpy()
sub = ev[mask].reset_index(drop=True)
y_np, g = sub.degree.to_numpy() - 1, g_all[mask]
N = len(y_np)
inp = json.loads((ROOT / "results" / "variant_inputs.json").read_text(encoding="utf-8"))
assert [r["group"] for r in inp] == sub.group.tolist()

raw = pd.read_csv(ROOT / "data" / "files_raw.csv", dtype={"sb_classes": str}, keep_default_na=False)
srcs = raw.groupby("group").dataset.agg(lambda s: frozenset(x.split("_")[0] for x in s))
only_fares = sub.group.map(srcs).map(lambda s: s == frozenset({"faresabbasai"})).to_numpy()

base, edited = [], {k: torch.zeros(N, 3, SIZE, SIZE, dtype=torch.uint8) for k in variants.KINDS}
have = {k: np.zeros(N, bool) for k in variants.KINDS}
for i, (p, r) in enumerate(zip(sub.path, inp)):
    im = Image.open(ROOT / p).convert("RGB")
    base.append(to_u8(im))
    if r["boxes"]:
        for k, v in (("wound_hidden", variants.paint(im, r["boxes"])), ("random_hidden", variants.paint(im, r["control"])),
                     ("crop", variants.crop(im, r["boxes"]))):
            edited[k][i], have[k][i] = to_u8(v), True
    if r["text"]:
        edited["text_masked"][i] = to_u8(variants.paint(im, [t["box"] for t in r["text"]]))
        have["text_masked"][i] = True
imgs = torch.stack(base).cuda()
edited = {k: v.cuda() for k, v in edited.items()}
y = torch.as_tensor(y_np, device="cuda")
print("images", N, {k: int(v.sum()) for k, v in have.items()}, "only burn dataset", int(only_fares.sum()), flush=True)

vision, cfg, encoder = load_vision()
pristine = {k: v.clone() for k, v in vision.state_dict().items()}


def fresh(seed):
    vision.load_state_dict(pristine)
    torch.manual_seed(seed)
    return Net(vision, cfg, encoder).cuda()


start = time.time()
if args.occlusion:
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(N), y_np, g))[:2]
    idx_all, maps = [], []
    for f, (tr, te) in enumerate(folds):
        t_in, v_in = split_inner(y_np, g, tr, f)
        net = fresh(f)
        info, _ = train_run(net, imgs, y, t_in, v_in, f"occ/f{f}", f)
        check = balanced_accuracy_score(y_np[te], predict(net, imgs, torch.as_tensor(te, device="cuda")).argmax(1).cpu())
        print("retrained", f, round(float(check), 4), flush=True)
        part = te[have["crop"][te]]
        for i in part:
            idx_all.append(int(i))
            maps.append(occlusion_map(net, imgs, int(i)))
        print(f"fold {f}: {len(part)} maps, {(time.time() - start) / 60:.1f} min", flush=True)
        del net
    np.savez_compressed(OUT / "occlusion.npz", idx=np.array(idx_all), maps=np.stack(maps))
    print("done", flush=True)
    sys.exit()

for s in SEEDS:
    file = OUT / f"seed{s}.npz"
    if file.exists():
        print("skip", file.name, flush=True)
        continue
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(np.zeros(N), y_np, g))[:1 if args.smoke else 5]
    test = np.full((N, 3), np.nan, np.float32)
    fold_id = np.full(N, -1)
    var = {k: np.full((N, 3), np.nan, np.float32) for k in variants.KINDS}
    cam = np.zeros((N, 729), np.float16)
    val_idx, val_fold, val_logits, runs, history = [], [], [], [], []
    for f, (tr, te) in enumerate(folds):
        seed = f + 1000 * s
        t_in, v_in = split_inner(y_np, g, tr, seed)
        assert not set(g[t_in]) & set(g[v_in]) and not set(g[tr]) & set(g[te])
        net = fresh(seed)
        info, h = train_run(net, imgs, y, t_in, v_in, f"s{s}/f{f}", seed)
        te_t = torch.as_tensor(te, device="cuda")
        test[te] = predict(net, imgs, te_t).float().cpu().numpy()
        fold_id[te] = f
        cam[te] = token_maps(net, imgs, te_t)
        for k in variants.KINDS:
            part = te[have[k][te]]
            if len(part):
                var[k][part] = predict(net, edited[k], torch.as_tensor(part, device="cuda")).float().cpu().numpy()
        val_idx.append(v_in)
        val_fold.append(np.full(len(v_in), f))
        val_logits.append(predict(net, imgs, torch.as_tensor(v_in, device="cuda")).float().cpu().numpy())
        info.update(seed=s, fold=f, test_bal=float(balanced_accuracy_score(y_np[te], test[te].argmax(1))))
        runs.append(info)
        history += h
        print(json.dumps(info), f"elapsed {(time.time() - start) / 60:.1f} min", flush=True)
        del net
    np.savez_compressed(file, test=test, fold=fold_id, cam=cam, val_idx=np.concatenate(val_idx), val_fold=np.concatenate(val_fold),
                        val_logits=np.concatenate(val_logits), y=y_np, **{f"var_{k}": v for k, v in var.items()})
    (OUT / f"seed{s}_runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    pd.DataFrame(history).to_csv(OUT / f"seed{s}_history.csv", index=False)

file = OUT / "source.npz"
if file.exists():
    print("skip source", flush=True)
else:
    shared = np.nonzero(~only_fares)[0]
    outside = np.nonzero(only_fares)[0]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(shared, y_np[shared], g[shared]))[:1 if args.smoke else 5]
    test = np.full((N, 3), np.nan, np.float32)
    out_logits = np.full((len(folds), len(outside), 3), np.nan, np.float32)
    runs = []
    for f, (a, b) in enumerate(folds):
        tr, te = shared[a], shared[b]
        t_in, v_in = split_inner(y_np, g, tr, f)
        net = fresh(f)
        info, _ = train_run(net, imgs, y, t_in, v_in, f"source/f{f}", f)
        test[te] = predict(net, imgs, torch.as_tensor(te, device="cuda")).float().cpu().numpy()
        keep = outside[~np.isin(g[outside], g[tr])]
        out_logits[f, np.isin(outside, keep)] = predict(net, imgs, torch.as_tensor(keep, device="cuda")).float().cpu().numpy()
        info.update(fold=f, test_bal=float(balanced_accuracy_score(y_np[te], test[te].argmax(1))))
        runs.append(info)
        print(json.dumps(info), f"elapsed {(time.time() - start) / 60:.1f} min", flush=True)
        del net
    np.savez_compressed(file, test=test, outside=outside, out_logits=out_logits, y=y_np)
    (OUT / "source_runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
print("done", round((time.time() - start) / 60, 1), "min", flush=True)
