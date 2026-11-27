"""Patch pooling from the power-mean inequality: mean vs log-sum-exp (learnable beta) vs max.

The encoder gives 729 patch vectors per image; finetune.py averages them (.mean(1)).
LSE_beta(x) = (1/beta) * log( (1/N) * sum_i exp(beta * x_i) )
  - beta -> 0   : arithmetic mean (current model)
  - beta -> inf : max over patches
  - mean <= LSE_beta <= max for every beta > 0 (Jensen), and LSE_beta grows with beta
    (power-mean inequality, proved via Hoelder), so beta smoothly moves the model from
    "average over the whole photo" to "look at the strongest patches".

Encoder is frozen and patch tokens are computed once, so only pooling + head are trained.
Same outer folds and groups as finetune.py; early stopping on an inner validation split.

  python scripts/pooling.py .
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from splits import loose_groups

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--seeds", type=int, default=3)
args = ap.parse_args()
ROOT = Path(args.root)
OUT = ROOT / "results"
SIZE, BATCH, MAX_EPOCHS, PATIENCE, MIN_DELTA = 378, 32, 80, 8, 0.003


class LSEPool(nn.Module):
    """Log-sum-exp pooling over patches with a learnable temperature beta > 0."""

    def __init__(self, dim, per_channel, beta0=1.0):
        super().__init__()
        raw = torch.log(torch.expm1(torch.tensor(beta0)))          # softplus^-1(beta0)
        self.raw = nn.Parameter(raw.repeat(dim if per_channel else 1))

    @property
    def beta(self):
        return F.softplus(self.raw) + 1e-3

    def forward(self, x):                                           # x: B x N x D
        b = self.beta
        return (torch.logsumexp(b * x, dim=1) - np.log(x.shape[1])) / b


class Head(nn.Module):
    def __init__(self, dim, pool):
        super().__init__()
        self.pool_name = pool
        self.pool = {"lse": LSEPool(dim, False), "lse_channel": LSEPool(dim, True)}.get(pool)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, 3))

    def forward(self, x):
        x = x.float()
        if self.pool_name == "mean":
            f = x.mean(1)
        elif self.pool_name == "max":
            f = x.amax(1)
        else:
            f = self.pool(x)
        return self.head(f)


@torch.no_grad()
def encode(paths):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).model
    encoder = sys.modules[type(model).__module__].vision_encoder
    vision, cfg = model.vision, model.config.vision
    tokens = []
    for i in tqdm(range(0, len(paths), 32), desc="encode"):
        x = torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))).permute(2, 0, 1)
                         for p in paths[i:i + 32]]).cuda().float().div_(127.5).sub_(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens.append(encoder(x.to(torch.bfloat16), vision, cfg).to(torch.float16))
    del model
    torch.cuda.empty_cache()
    return torch.cat(tokens)


def train(T, y, tr, va, pool, seed):
    torch.manual_seed(seed)
    net = Head(T.shape[2], pool).cuda()
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr].cpu().numpy(), minlength=3)), dtype=torch.float32, device="cuda")
    groups = [{"params": net.head.parameters(), "lr": 1e-3}]
    if net.pool is not None:
        groups.append({"params": net.pool.parameters(), "lr": 1e-2, "weight_decay": 0})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    best, best_loss, wait = None, float("inf"), 0
    tr_t, va_t = torch.as_tensor(tr, device="cuda"), torch.as_tensor(va, device="cuda")
    for epoch in range(MAX_EPOCHS):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t), device="cuda")]
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = F.cross_entropy(net(T[b]), y[b], weight=w, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = F.cross_entropy(net(T[va_t]), y[va_t], weight=w).item()
        if v < best_loss - MIN_DELTA:
            best_loss, wait = v, 0
            best = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best)
    net.eval()
    return net


def scores(t, p):
    return dict(balanced_accuracy=round(float(balanced_accuracy_score(t, p)), 4), correct=int((t == p).sum()),
                kappa_quadratic=round(float(cohen_kappa_score(t, p, weights="quadratic")), 4),
                under_3rd=round(float(((t == 2) & (p < 2)).sum() / (t == 2).sum()), 4))


ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
mask = (ev.degree > 0).to_numpy()
sub = ev[mask].reset_index(drop=True)
y_np = sub.degree.to_numpy() - 1
g = loose_groups(ev.path)[mask]
T = encode(list(sub.path))
y = torch.as_tensor(y_np, device="cuda")
print("tokens", tuple(T.shape))

POOLS = ["mean", "max", "lse", "lse_channel"]
start = time.time()
oof = {p: np.zeros((args.seeds, len(y_np)), int) for p in POOLS}
betas = {"lse": [], "lse_channel": []}
for s in range(args.seeds):
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y_np, y_np, g)):
        a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=f).split(tr, y_np[tr], g[tr]))
        t_in, v_in = tr[a], tr[b]
        for p in POOLS:
            net = train(T, y, t_in, v_in, p, 100 * s + f)
            with torch.no_grad():
                oof[p][s, te] = net(T[torch.as_tensor(te, device="cuda")]).argmax(1).cpu().numpy()
            if net.pool is not None:
                bt = net.pool.beta.detach().cpu().numpy()
                betas[p].append(bt)
        print(f"split {s} fold {f}: " + "  ".join(f"{p} {balanced_accuracy_score(y_np[te], oof[p][s, te]):.3f}" for p in POOLS), flush=True)

res = {"minutes": round((time.time() - start) / 60, 1), "n": len(y_np), "seeds": args.seeds}
for p in POOLS:
    per = [scores(y_np, oof[p][s]) for s in range(args.seeds)]
    res[p] = {k: round(float(np.mean([r[k] for r in per])), 4) for k in per[0]}
    res[p]["per_split_balanced"] = [r["balanced_accuracy"] for r in per]

rng = np.random.default_rng(0)
ug = np.unique(g)
idx = {u: np.nonzero(g == u)[0] for u in ug}
for p in ("max", "lse", "lse_channel"):
    d = []
    for _ in range(2000):
        i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        d.append(np.mean([balanced_accuracy_score(y_np[i], oof[p][s, i]) - balanced_accuracy_score(y_np[i], oof["mean"][s, i])
                          for s in range(args.seeds)]))
    res[f"{p}_minus_mean_ci95"] = np.percentile(d, [2.5, 97.5]).round(4).tolist()
res["beta_lse_per_fold"] = [round(float(b[0]), 3) for b in betas["lse"]]
bc = np.concatenate(betas["lse_channel"])
res["beta_lse_channel_quantiles_5_50_95"] = np.percentile(bc, [5, 50, 95]).round(3).tolist()
(OUT / "pooling_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=1))
