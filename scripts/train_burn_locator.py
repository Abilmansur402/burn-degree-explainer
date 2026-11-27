"""Where on the photo is the burn? A per-patch linear probe on the frozen Moondream encoder.

Each of the 729 patches (14x14 px of the 378x378 photo) gets a vector from a frozen shared block
(the same vectors every ensemble member starts from). A logistic regression on that vector says
"burn" or "not burn" for the patch; neighbouring patches are averaged 3x3; patches above a threshold
form the burn mask, its connected parts become boxes.

Training labels:
  - positives: patches at least half inside a YOLO box of Skin Burn Dataset (947 labelled photos)
  - negatives: patches outside every box, plus all patches of non-burn wounds of Wound dataset
    (cuts, abrasions, bruises, lacerations, stab wounds, ingrown nails); patches partly inside a box are ignored
Check: 5-fold GroupKFold over look-alike groups. Fair image-level test of "burn / not burn":
Wound dataset burns (never used here, no boxes) against the held-out non-burn wounds of the same dataset.

  python scripts/train_burn_locator.py .
Writes models/ensemble/burn_locator.pt and results/locator_metrics.json.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import burn_core
import splits

splits.tqdm = lambda x, **k: x
ROOT = Path(sys.argv[1])
BLOCKS = tuple(int(b) - 1 for b in sys.argv[2].split(",")) if len(sys.argv) > 2 else (11, 17, 22)   # blocks 12, 18, 23 (frozen, shared)
GRID, DEV = burn_core.GRID, "cuda"
NONBURN = ["Abrasions", "Bruises", "Cut", "Laceration", "Stab_wound", "Ingrown_nails"]
torch.manual_seed(0)
t0 = time.time()

# ---------- data ----------
ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
ev["path"] = ev.path.str.replace("\\", "/", regex=False)
sub = ev[ev.degree > 0].reset_index(drop=True)
inp = json.loads((ROOT / "results" / "variant_inputs.json").read_text(encoding="utf-8"))
assert [r["group"] for r in inp] == sub.group.tolist()
burn_items = [(p, r["boxes"]) for p, r in zip(sub.path, inp) if r["boxes"]]
WD = ROOT / "data" / "yasinpratomo_wound" / "Wound_dataset"
neg_items = [(str(p.relative_to(ROOT)).replace("\\", "/"), []) for f in NONBURN for p in sorted((WD / f).glob("*.jpg"))]
test_burns = [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted((WD / "Burns").glob("*.jpg"))]
items = burn_items + neg_items
paths = [p for p, _ in items]
is_burn_img = np.array([bool(b) for _, b in items])
groups = splits.loose_groups([str(ROOT / p) for p in paths])
print(f"photos: {is_burn_img.sum()} with burn boxes, {(~is_burn_img).sum()} non-burn wounds; held-out Wound burns {len(test_burns)}", flush=True)


def coverage(boxes):
    """Fraction of each of the 27x27 patches covered by the union of boxes (normalised x0, y0, x1, y1)."""
    s = (np.arange(GRID * 7) + 0.5) / (GRID * 7)
    xx, yy = np.meshgrid(s, s)
    inside = np.zeros_like(xx, bool)
    for x0, y0, x1, y1 in boxes:
        inside |= (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    return inside.reshape(GRID, 7, GRID, 7).mean((1, 3))


cov = np.stack([coverage(b) for _, b in items])                         # N x 27 x 27
lab = (cov >= 0.5).astype(np.float32)
wgt = ((cov >= 0.5) | (cov == 0)).astype(np.float32)                    # ignore partly covered patches

# ---------- frozen tokens ----------
ens = burn_core.BurnEnsemble(ROOT)


@torch.no_grad()
def tokens(path_list, bs=32):
    out = {b: [] for b in BLOCKS}
    for i in range(0, len(path_list), bs):
        x = torch.stack([burn_core.to_input(Image.open(ROOT / p))[1] for p in path_list[i:i + bs]]).to(DEV)
        with ens.autocast():
            h = ens.vision["patch_emb"](ens._patches(x)) + ens.vision.pos_emb
            for j, blk in enumerate(ens.shared):
                h, _ = burn_core.block_forward(h, blk, ens.cfg.enc_n_heads)
                if j in out:
                    out[j].append(h.to(torch.float16))
    return {b: torch.cat(v) for b, v in out.items()}                    # N x 729 x 1152 on GPU


T = tokens(paths)
T_test = tokens(test_burns)
print(f"tokens ready {(time.time() - t0) / 60:.1f} min, GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
Y = torch.from_numpy(lab.reshape(len(items), -1)).to(DEV)
W = torch.from_numpy(wgt.reshape(len(items), -1)).to(DEV)


def fit(X, idx, epochs=6, bs=65536):
    """Logistic regression on standardised patch vectors, class-balanced, AdamW."""
    Xi = X[idx].reshape(-1, X.shape[-1])
    yi, wi = Y[idx].reshape(-1), W[idx].reshape(-1)
    keep = wi > 0
    Xi, yi = Xi[keep], yi[keep]
    mu = Xi.float().mean(0)
    sd = Xi.float().std(0) + 1e-4
    lin = torch.nn.Linear(X.shape[-1], 1).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=2e-3, weight_decay=1e-3)
    pw = (yi == 0).sum() / (yi == 1).sum()
    for _ in range(epochs):
        perm = torch.randperm(len(yi), device=DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(lin(((Xi[b].float() - mu) / sd)).squeeze(1), yi[b], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(w=lin.weight.detach()[0], b=lin.bias.detach()[0], mu=mu, sd=sd)


@torch.no_grad()
def prob_map(m, X):
    z = ((X.float() - m["mu"]) / m["sd"]) @ m["w"] + m["b"]
    p = torch.sigmoid(z).reshape(-1, 1, GRID, GRID)
    return F.avg_pool2d(p, 3, 1, 1, count_include_pad=False)[:, 0]       # 3x3 neighbour average


def iou(pred, gt):
    inter, union = (pred & gt).sum((1, 2)), (pred | gt).sum((1, 2))
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


# ---------- cross-validation ----------
folds = list(GroupKFold(5).split(np.zeros(len(items)), is_burn_img, groups))
res = {}
for blk in BLOCKS:
    P = np.zeros((len(items), GRID, GRID), np.float32)
    test_scores = []
    for tr, te in folds:
        m = fit(T[blk], torch.as_tensor(tr, device=DEV))
        P[te] = prob_map(m, T[blk][torch.as_tensor(te, device=DEV)]).cpu().numpy()
        test_scores.append(prob_map(m, T_test[blk]).cpu().numpy())
    bi = is_burn_img
    keep = wgt[bi].ravel() > 0
    patch_auc = roc_auc_score(lab[bi].ravel()[keep], P[bi].ravel()[keep])
    flat = P[bi].reshape(bi.sum(), -1).argmax(1)
    pointing = lab[bi].reshape(bi.sum(), -1)[np.arange(bi.sum()), flat].mean()
    gt = cov[bi] >= 0.5
    ths = np.round(np.arange(0.3, 0.91, 0.05), 2)
    mean_iou = {float(t): float(iou(P[bi] >= t, gt).mean()) for t in ths}
    t_best = max(mean_iou, key=mean_iou.get)
    # image level "is there a burn": top-5% patch probability. Fair test: Wound burns vs Wound non-burns.
    score = lambda Q: np.sort(Q.reshape(len(Q), -1), 1)[:, -36:].mean(1)
    s_test = score(np.mean(test_scores, 0))
    s_neg = score(P[~bi])
    img_auc = roc_auc_score(np.r_[np.ones(len(s_test)), np.zeros(len(s_neg))], np.r_[s_test, s_neg])
    img_thr = float(np.quantile(s_test, 0.05))      # "burn found" threshold: 95% of held-out Wound burns pass
    res[blk] = dict(block=blk + 1, patch_auroc=round(float(patch_auc), 4), pointing_game=round(float(pointing), 4),
                    mean_iou_best=round(mean_iou[t_best], 4), threshold=t_best,
                    image_auroc_wound_burns_vs_nonburns=round(float(img_auc), 4),
                    nonburn_flagged_at_threshold=round(float((s_neg >= t_best).mean()), 4),
                    wound_burns_found_at_threshold=round(float((s_test >= t_best).mean()), 4),
                    image_threshold=round(img_thr, 4), image_threshold_burns_found=round(float((s_test >= img_thr).mean()), 4),
                    image_threshold_nonburn_flagged=round(float((s_neg >= img_thr).mean()), 4))
    print(json.dumps(res[blk]), f"{(time.time() - t0) / 60:.1f} min", flush=True)

best = max(res, key=lambda b: res[b]["mean_iou_best"] + res[b]["patch_auroc"])
print("chosen block", best + 1, flush=True)
m = fit(T[best], torch.arange(len(items), device=DEV))
torch.save({"block": best, "w": m["w"].cpu(), "b": m["b"].cpu(), "mu": m["mu"].cpu(), "sd": m["sd"].cpu(),
            "threshold": res[best]["threshold"], "image_threshold": res[best]["image_threshold"], "cv": res[best], "n_burn_photos": int(is_burn_img.sum()),
            "n_nonburn_photos": int((~is_burn_img).sum())}, ROOT / "models" / "ensemble" / "burn_locator.pt")
(ROOT / "results" / "locator_metrics.json").write_text(json.dumps({"chosen_block": best + 1, "by_block": {str(k + 1): v for k, v in res.items()}},
                                                                   indent=1), encoding="utf-8")
print("saved", round((time.time() - t0) / 60, 1), "min", flush=True)
