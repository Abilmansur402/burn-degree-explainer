"""Calibrate the ensemble's decision rules on out-of-fold outputs. CPU, under a minute.

For every labelled image, results/finetune_seeds/seed{0,1,2}.npz hold test logits from three models
that never saw that image (three different 5-fold splits). Their averaged probabilities stand in for
the final 3-model ensemble on a new photo.

Writes models/ensemble/calibration.json:
  - conformal thresholds q_hat for alpha 0.10 and 0.05 (score = 1 - p_true)
  - coverage check: calibrate on half of the look-alike groups, test on the other half, 500 times
  - cost matrices and their out-of-fold results
  - out-of-fold metrics of the ensemble, for the app's "how reliable is this" panel

  python scripts/calibrate_ensemble.py .
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "scripts"))
import splits

splits.tqdm = lambda x, **k: x
ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
ev["path"] = ev.path.str.replace("\\", "/", regex=False)
mask = (ev.degree > 0).to_numpy()
y = ev.degree.to_numpy()[mask] - 1
g = splits.loose_groups([str(ROOT / p) for p in ev.path[mask]])
S = [np.load(ROOT / "results" / "finetune_seeds" / f"seed{s}.npz") for s in range(3)]
assert all((s["y"] == y).all() for s in S)
P = np.mean([softmax(s["test"], 1) for s in S], 0)
n = len(y)

COSTS = {
    "standard": {"name": "Обычное (самая вероятная степень)", "C": [[0, 1, 1], [1, 0, 1], [1, 1, 0]]},
    "cautious": {"name": "Осторожное (занижение в 3 раза дороже завышения)", "C": [[0, 1, 2], [3, 0, 1], [6, 3, 0]]},
}


def qhat(scores, alpha):
    m = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((m + 1) * (1 - alpha)) / m), method="higher"))


def summary(pred):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return dict(balanced_accuracy=round(float(balanced_accuracy_score(y, pred)), 4),
                accuracy=round(float((pred == y).mean()), 4),
                kappa_quadratic=round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
                correct=int((pred == y).sum()), n=int(n),
                recall_per_degree=[round(float(cm[i, i] / cm[i].sum()), 4) for i in range(3)],
                under_3rd=round(float(((y == 2) & (pred < 2)).sum() / (y == 2).sum()), 4),
                confusion_true_rows=cm.tolist())


scores = 1 - P[np.arange(n), y]
out = {"note": "Out-of-fold estimate: each image scored by 3 models that did not see it. Agreement with Kaggle labels, not clinical truth.",
       "n_images": int(n), "class_counts": np.bincount(y).tolist(),
       "ensemble": summary(P.argmax(1)),
       "members_oof": [summary(softmax(s["test"], 1).argmax(1)) for s in S],
       "costs": {}, "conformal": {}}
for k, c in COSTS.items():
    C = np.array(c["C"], float)
    out["costs"][k] = dict(name=c["name"], C=c["C"], oof=summary((P @ C).argmin(1)))

rng = np.random.default_rng(0)
ug = np.unique(g)
for alpha in (0.10, 0.05):
    q = qhat(scores, alpha)
    sets = (1 - P) <= q
    sz = sets.sum(1)
    cov_checks, size_checks = [], []
    for _ in range(500):
        cal_g = rng.choice(ug, len(ug) // 2, replace=False)
        cal = np.isin(g, cal_g)
        qh = qhat(scores[cal], alpha)
        st = (1 - P[~cal]) <= qh
        cov_checks.append(st[np.arange((~cal).sum()), y[~cal]].mean())
        size_checks.append(st.sum(1).mean())
    one = sz == 1
    out["conformal"][f"{alpha:.2f}"] = dict(
        alpha=alpha, q_hat=round(q, 6), promised_coverage=1 - alpha,
        coverage_split_check_mean=round(float(np.mean(cov_checks)), 4),
        coverage_split_check_p5=round(float(np.percentile(cov_checks, 5)), 4),
        mean_set_size_split_check=round(float(np.mean(size_checks)), 3),
        share_single=round(float(one.mean()), 4),
        accuracy_when_single=round(float((P.argmax(1) == y)[one].mean()), 4),
        set_size_counts=[int((sz == k).sum()) for k in (1, 2, 3)])

(ROOT / "models" / "ensemble").mkdir(parents=True, exist_ok=True)
(ROOT / "models" / "ensemble" / "calibration.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
