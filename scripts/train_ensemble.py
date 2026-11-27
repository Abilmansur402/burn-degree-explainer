"""Train the final 3-model ensemble on all 1078 labelled images and save reference features.

Member 0 is the existing models/burn_degree.pt (inner split seed 99). Members 1 and 2 use the same
recipe as scripts/finetune.py (top4_blocks) with inner split seeds 100 and 101. Their quality is the
cross-validated estimate of the 3-seed ensemble (results/improve.log), not a new test.

Also writes models/ensemble/reference.npz: pooled encoder features of every labelled image under each
member, used by the app to show the most similar labelled images.

  python scripts/train_ensemble.py .
"""
import json, shutil, sys, time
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

splits.tqdm = lambda x, **k: x
ROOT = Path(sys.argv[1])
OUT = ROOT / "models" / "ensemble"
OUT.mkdir(parents=True, exist_ok=True)
SIZE, BATCH, N_BLOCKS, MAX_EPOCHS, PATIENCE, MIN_DELTA = 378, 32, 4, 40, 6, 0.005
HEAD_LR, ENC_LR, REVISION = 1e-3, 1e-5, "2025-06-21"
MEMBERS = {0: 99, 1: 100, 2: 101}
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def load_vision():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("vikhyatk/moondream2", revision=REVISION, trust_remote_code=True,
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

    def pooled(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.encoder(x, self.vision, self.cfg).mean(1).float()

    def forward(self, x):
        return self.head(self.pooled(x))


def augment(x):
    b = x.shape[0]
    r = lambda lo, hi: torch.empty(b, device=x.device).uniform_(lo, hi)
    ang, s = r(-15, 15).deg2rad(), r(0.85, 1.15)
    flip = torch.where(torch.rand(b, device=x.device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = ang.cos() * s * flip, -ang.sin() * s
    theta[:, 1, 0], theta[:, 1, 1] = ang.sin() * s * flip, ang.cos() * s
    theta[:, 0, 2], theta[:, 1, 2] = r(-0.08, 0.08), r(-0.08, 0.08)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    return (x * r(0.9, 1.1)[:, None, None, None]).clamp(-1, 1)


def as_input(imgs, idx):
    return imgs[idx].float().div_(127.5).sub_(1)


@torch.no_grad()
def run(fn, imgs, idx):
    return torch.cat([fn(as_input(imgs, idx[i:i + 64])) for i in range(0, len(idx), 64)])


def train_run(net, imgs, y, tr, va, tag, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr].cpu().numpy(), minlength=3)), dtype=torch.float32, device="cuda")
    opt = torch.optim.AdamW([{"params": net.head.parameters(), "lr": HEAD_LR},
                             {"params": [p for p in net.vision.parameters() if p.requires_grad], "lr": ENC_LR}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2, threshold=MIN_DELTA, threshold_mode="abs")
    trainable = {k: v for k, v in net.named_parameters() if v.requires_grad}
    best, best_loss, best_epoch, wait, last = None, float("inf"), 0, 0, 0
    t_idx, v_idx = torch.as_tensor(tr, device="cuda"), torch.as_tensor(va, device="cuda")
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
        net.eval()
        v_logits = run(net, imgs, v_idx)
        v_loss = F.cross_entropy(v_logits, y[v_idx], weight=w).item()
        v_bal = balanced_accuracy_score(y[v_idx].cpu(), v_logits.argmax(1).cpu())
        sched.step(v_loss)
        last = epoch
        print(f"{tag} ep{epoch:02d} val {v_loss:.3f} val_bal {v_bal:.3f}", flush=True)
        if v_loss < best_loss - MIN_DELTA:
            best_loss, best_epoch, wait = v_loss, epoch, 0
            best = {k: v.detach().clone() for k, v in trainable.items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    for k, v in trainable.items():
        v.data.copy_(best[k])
    return dict(tag=tag, best_epoch=best_epoch, stopped_epoch=last, best_val_loss=best_loss)


ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
ev["path"] = ev.path.str.replace("\\", "/", regex=False)
g_all = splits.loose_groups(ev.path)
mask = (ev.degree > 0).to_numpy()
sub = ev[mask].reset_index(drop=True)
y_np, g = sub.degree.to_numpy() - 1, g_all[mask]
raw = pd.read_csv(ROOT / "data" / "files_raw.csv", dtype={"sb_classes": str}, keep_default_na=False)
srcs = raw.groupby("group").dataset.agg(lambda s: "+".join(sorted({x.split("_")[0] for x in s})))
imgs = torch.stack([torch.from_numpy(np.array(Image.open(ROOT / p).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))).permute(2, 0, 1)
                    for p in sub.path]).cuda()
y = torch.as_tensor(y_np, device="cuda")
print("images", len(sub), np.bincount(y_np), flush=True)

vision, cfg, encoder = load_vision()
pristine = {k: v.clone() for k, v in vision.state_dict().items()}
idx = np.arange(len(y_np))
start = time.time()
feats = []
for m, seed in MEMBERS.items():
    file = OUT / f"m{m}.pt"
    vision.load_state_dict(pristine)
    torch.manual_seed(seed)
    net = Net(vision, cfg, encoder).cuda()
    if m == 0 and not file.exists() and (ROOT / "models" / "burn_degree.pt").exists():
        shutil.copy(ROOT / "models" / "burn_degree.pt", file)
    if file.exists():
        ck = torch.load(file, map_location="cpu", weights_only=False)
        missing, unexpected = net.load_state_dict(ck["state"], strict=False)
        assert not unexpected and not any(k.startswith("head") for k in missing)
        print("loaded", file.name, ck.get("info"), flush=True)
    else:
        a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(idx, y_np, g))
        info = train_run(net, imgs, y, idx[a], idx[b], f"member{m}", seed)
        info.update(seed=seed, val_idx=idx[b].tolist())
        keep = {k: v.cpu() for k, v in net.state_dict().items()
                if k.startswith("head") or dict(net.named_parameters()).get(k, torch.empty(0)).requires_grad}
        torch.save({"state": keep, "config": "top4_blocks", "revision": REVISION, "classes": [1, 2, 3], "info": info}, file)
        print("saved", file.name, {k: v for k, v in info.items() if k != "val_idx"}, f"{(time.time() - start) / 60:.1f} min", flush=True)
    net.eval()
    feats.append(run(net.pooled, imgs, torch.as_tensor(idx, device="cuda")).cpu().numpy().astype(np.float16))
    del net
    torch.cuda.empty_cache()

np.savez_compressed(OUT / "reference.npz", feats=np.stack(feats), y=y_np, group=g, path=sub.path.to_numpy(),
                    source=sub.group.map(srcs).fillna("?").to_numpy())
print("done", round((time.time() - start) / 60, 1), "min", flush=True)
