"""Ordinal loss for burn degree: cross-entropy vs squared Earth Mover's Distance (Wasserstein-2 on the CDF).

For ordered classes 1 < 2 < 3 the 1-D Wasserstein distance between the predicted distribution p
and the true one-hot q is the L_p distance between their cumulative distributions:
    W_p(p, q) = || CDF(p) - CDF(q) ||_p      (Minkowski: this is a metric on distributions)
Cross-entropy treats "1 vs 3" and "1 vs 2" as equally wrong; EMD penalises the far error more.
Squared version (Hou et al., 2016): EMD^2 = sum_k (CDF_p[k] - CDF_q[k])^2.

Frozen Moondream encoder, mean pooling, same folds/groups/early stopping as scripts/pooling.py.

  python scripts/ordinal_loss.py .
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


@torch.no_grad()
def encode(paths):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).model
    encoder = sys.modules[type(model).__module__].vision_encoder
    out = []
    for i in tqdm(range(0, len(paths), 32), desc="encode"):
        x = torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))).permute(2, 0, 1)
                         for p in paths[i:i + 32]]).cuda().float().div_(127.5).sub_(1)
        out.append(encoder(x.to(torch.bfloat16), model.vision, model.config.vision).float().mean(1))
    del model
    torch.cuda.empty_cache()
    return torch.cat(out)


def emd2(logits, y, w):
    cdf_p = torch.cumsum(logits.softmax(1), 1)
    cdf_q = torch.cumsum(F.one_hot(y, 3).float(), 1)
    per = ((cdf_p - cdf_q) ** 2).sum(1)
    return (per * w[y]).sum() / w[y].sum()


LOSSES = {
    "ce": lambda z, y, w: F.cross_entropy(z, y, weight=w, label_smoothing=0.1),
    "emd2": emd2,
    "ce+emd2": lambda z, y, w: F.cross_entropy(z, y, weight=w, label_smoothing=0.1) + emd2(z, y, w),
}


def train(X, y, tr, va, loss_name, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.LayerNorm(X.shape[1]), nn.Dropout(0.3), nn.Linear(X.shape[1], 3)).cuda()
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr].cpu().numpy(), minlength=3)), dtype=torch.float32, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    fn = LOSSES[loss_name]
    best, best_loss, wait = None, float("inf"), 0
    tr_t, va_t = torch.as_tensor(tr, device="cuda"), torch.as_tensor(va, device="cuda")
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t), device="cuda")]
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = fn(net(X[b]), y[b], w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = fn(net(X[va_t]), y[va_t], w).item()
        if v < best_loss - MIN_DELTA:
            best_loss, wait = v, 0
            best = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best)
    return net.eval()


ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
mask = (ev.degree > 0).to_numpy()
sub = ev[mask].reset_index(drop=True)
y_np = sub.degree.to_numpy() - 1
g = loose_groups(ev.path)[mask]
X = encode(list(sub.path))
y = torch.as_tensor(y_np, device="cuda")

start = time.time()
oof = {k: np.zeros((args.seeds, len(y_np)), int) for k in LOSSES}
for s in range(args.seeds):
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y_np, y_np, g)):
        a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=f).split(tr, y_np[tr], g[tr]))
        for k in LOSSES:
            net = train(X, y, tr[a], tr[b], k, 100 * s + f)
            with torch.no_grad():
                oof[k][s, te] = net(X[torch.as_tensor(te, device="cuda")]).argmax(1).cpu().numpy()

def sc(t, p):
    return dict(balanced_accuracy=balanced_accuracy_score(t, p), correct=(t == p).sum(),
                kappa_quadratic=cohen_kappa_score(t, p, weights="quadratic"),
                off_by_two=(np.abs(t - p) == 2).sum(), under_3rd=((t == 2) & (p < 2)).sum() / (t == 2).sum())

res = {"minutes": round((time.time() - start) / 60, 1)}
for k in LOSSES:
    per = [sc(y_np, oof[k][s]) for s in range(args.seeds)]
    res[k] = {m: round(float(np.mean([r[m] for r in per])), 4) for m in per[0]}
rng = np.random.default_rng(0)
ug = np.unique(g); idx = {u: np.nonzero(g == u)[0] for u in ug}
for k in ("emd2", "ce+emd2"):
    for metric, fn in (("balanced", balanced_accuracy_score), ("kappa", lambda t, p: cohen_kappa_score(t, p, weights="quadratic"))):
        d = []
        for _ in range(1000):
            i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            d.append(np.mean([fn(y_np[i], oof[k][s, i]) - fn(y_np[i], oof["ce"][s, i]) for s in range(args.seeds)]))
        res[f"{k}_minus_ce_{metric}_ci95"] = np.percentile(d, [2.5, 97.5]).round(4).tolist()
(OUT / "ordinal_loss_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=1))
