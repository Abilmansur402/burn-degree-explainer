"""Track A check: similar-burn retrieval metrics on existing embeddings, plus full image vs wound crop (E2).

Relevance = same degree. A query never retrieves photos from its own look-alike group (pHash Hamming <= 10).
"strict" also removes re-cropped / mirrored copies that pHash misses (frozen Moondream cosine >= 0.99).

  python scripts/retrieval_eval.py .
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bal, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "scripts"))
import splits

splits.tqdm = lambda x, **k: x
ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
ev["path"] = ev.path.str.replace("\\", "/", regex=False)
g_all = splits.loose_groups([str(ROOT / p) for p in ev.path])
mask = (ev.degree > 0).to_numpy()
y, g = ev.degree.to_numpy()[mask] - 1, g_all[mask]
n = len(y)


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


feats = {"Moondream ViT (frozen)": np.load(ROOT / "results" / "features_moondream.npy")[mask],
         "ConvNeXt (frozen)": np.load(ROOT / "results" / "features_convnext.npy")[mask]}
md = unit(feats["Moondream ViT (frozen)"])
S_md = md @ md.T
same_group = g[:, None] == g[None, :]
near_copy = (S_md >= 0.99) & ~same_group


def retrieval(X, exclude, K=10):
    Xn = unit(X)
    S = Xn @ Xn.T
    S[exclude] = -np.inf
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, axis=1)[:, :K]
    rel = (y[top] == y[:, None]).astype(float)                # n x K
    n_rel = np.array([(y == y[i]).sum() - exclude[i][y == y[i]].sum() - 1 for i in range(n)])
    ap = (np.cumsum(rel, 1) / np.arange(1, K + 1) * rel).sum(1) / np.minimum(n_rel, K)
    disc = 1 / np.log2(np.arange(2, K + 2))
    ndcg = (rel * disc).sum(1) / np.array([disc[:min(r, K)].sum() for r in n_rel])
    vote = np.array([np.bincount(y[t], minlength=3).argmax() for t in top])
    return {"P@1": rel[:, 0].mean(), "P@5": rel[:, :5].mean(), "P@10": rel.mean(), "mAP@10": ap.mean(), "nDCG@10": ndcg.mean(),
            "kNN-10 bal.acc": bal(y, vote), "kNN-10 macro-F1": f1_score(y, vote, average="macro")}


rows = []
for name, X in feats.items():
    for setting, excl in (("leaky: only exact self removed", np.zeros((n, n), bool)),
                          ("group split (pHash <= 10)", same_group), ("strict (+ re-cropped copies)", same_group | near_copy)):
        rows.append(dict(embedding=name, setting=setting, **retrieval(X, excl)))
R = pd.DataFrame(rows)
print("=== Retrieval: relevance = same degree, 1078 labelled photos ===")
print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\nre-cropped/mirrored copies pHash missed: {int(np.triu(near_copy).sum())} pairs, "
      f"{int(near_copy.any(1).sum())} photos, label conflicts {int(np.triu(near_copy & (y[:, None] != y[None, :])).sum())}")

print("\n=== E2: full image vs wound crop (YOLO boxes of Skin Burn Dataset) ===")
S3 = [np.load(ROOT / "results" / "finetune_seeds" / f"seed{s}.npz") for s in range(3)]
have = ~np.isnan(S3[0]["var_crop"]).any(1)
for k in ("test", "var_crop", "var_wound_hidden", "var_random_hidden"):
    P = np.mean([softmax(s[k][have], 1) for s in S3], 0)
    lab = {"test": "full photo", "var_crop": "wound box only", "var_wound_hidden": "wound painted over", "var_random_hidden": "random area painted over"}[k]
    print(f"fine-tuned ensemble, tested on {lab:28s} bal.acc {bal(y[have], P.argmax(1)):.3f}  macro-F1 {f1_score(y[have], P.argmax(1), average='macro'):.3f}  (n={have.sum()})")
# frozen features + logistic regression trained and tested on the same view
crop = np.load(ROOT / "results" / "features_variant_crop.npy")
crop = crop[mask] if len(crop) == len(mask) else crop
if len(crop) == n:
    for lab, X in (("full photo", feats["Moondream ViT (frozen)"]), ("wound box only", crop)):
        Xh, yh, gh = X[have], y[have], g[have]
        out = np.zeros(len(yh), int)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xh, yh, gh):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")).fit(Xh[tr], yh[tr])
            out[te] = m.predict(Xh[te])
        print(f"frozen Moondream + logreg, trained and tested on {lab:15s} bal.acc {bal(yh, out):.3f}  macro-F1 {f1_score(yh, out, average='macro'):.3f}")
else:
    print("features_variant_crop.npy has", len(crop), "rows; skipped")
R.to_csv(ROOT / "results" / "retrieval_eval.csv", index=False)
