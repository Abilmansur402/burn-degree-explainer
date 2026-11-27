"""Cheap CPU experiments on saved out-of-fold outputs: ensemble, stacking, ordinal, cost-sensitive, conformal."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bal, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "scripts"))
from splits import loose_groups
import os; os.chdir(ROOT)

ev = pd.read_csv("data/eval_set.csv")
mask = (ev.degree > 0).to_numpy()
y = ev.degree.to_numpy()[mask] - 1
g = loose_groups(ev.path[mask].tolist())
Xm = np.load("results/features_moondream.npy")[mask]
Xc = np.load("results/features_convnext.npy")[mask]
S = [np.load(f"results/finetune_seeds/seed{s}.npz") for s in range(3)]
assert all((s["y"] == y).all() for s in S)

def rep(name, p, extra=""):
    k = cohen_kappa_score(y, p, weights="quadratic")
    under3 = ((y == 2) & (p < 2)).sum() / (y == 2).sum()
    print(f"{name:52s} bal {bal(y, p):.3f}  acc {(p == y).mean():.3f}  kappa {k:.3f}  верно {int((p == y).sum())}/{len(y)}  занижение3 {under3:.3f} {extra}")

def boot_diff(pa, pb, reps=2000):
    rng = np.random.default_rng(0); ug = np.unique(g); idx = {u: np.nonzero(g == u)[0] for u in ug}
    d = []
    for _ in range(reps):
        i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        d.append(bal(y[i], pa[i]) - bal(y[i], pb[i]))
    return np.percentile(d, [2.5, 97.5]).round(3)

print("=== База: дообученная модель, каждое из 3 разбиений отдельно")
P = [softmax(s["test"], 1) for s in S]
for i, p in enumerate(P):
    rep(f"finetune seed{i}", p.argmax(1))
base = P[0].argmax(1)

print("\n=== 1. Ансамбль (усреднение вероятностей 3 моделей)")
Pens = np.mean(P, 0)
rep("ансамбль 3 дообученных", Pens.argmax(1), f"CI разницы с seed0 {boot_diff(Pens.argmax(1), base)}")

def oof(X, seed=0, C=0.01, fn=None):
    out = np.zeros((len(y), 3))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        out[te] = (fn or (lambda a, b, c: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(a, b).predict_proba(c)))(X[tr], y[tr], X[te])
    return out

print("\n=== 2. Линейная регрессия на признаках и объединение моделей")
Pm, Pc = oof(Xm), oof(Xc)
rep("logreg Moondream", Pm.argmax(1))
rep("logreg ConvNeXt", Pc.argmax(1))
rep("logreg Moondream+ConvNeXt (склейка признаков)", oof(np.hstack([Xm, Xc])).argmax(1))
Pall = (3 * Pens + Pm + Pc) / 5
rep("ансамбль: 3 дообуч. + logreg MD + logreg CN", Pall.argmax(1), f"CI {boot_diff(Pall.argmax(1), base)}")

print("\n=== 3. Порядковая модель (степени упорядочены): P(y>1), P(y>2) -> 2 бинарные регрессии")
def ordinal(a, b, c):
    q = []
    for k in (0, 1):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")).fit(a, (b > k).astype(int))
        q.append(m.predict_proba(c)[:, 1])
    q1, q2 = q[0], np.minimum(q[1], q[0])
    return np.stack([1 - q1, q1 - q2, q2], 1)
Po = oof(Xm, fn=ordinal)
rep("ordinal logreg Moondream", Po.argmax(1))

print("\n=== 4. Байесовское решение с матрицей стоимости ошибок (вероятности ансамбля)")
for name, cost in {
    "0-1 (обычный argmax)": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
    "|i-j| (ошибка на 2 степени вдвое хуже)": [[0, 1, 2], [1, 0, 1], [2, 1, 0]],
    "занижение в 3 раза дороже завышения": [[0, 1, 2], [3, 0, 1], [6, 3, 0]],
}.items():
    C = np.array(cost, float)  # C[true, pred]
    rep(f"min E[cost]: {name}", (Pens @ C).argmin(1))

print("\n=== 5. Конформное предсказание (гарантия покрытия), калибровка на внутр. валидации seed0")
s0 = S[0]
for alpha in (0.10, 0.05):
    cover, size, single, single_ok = [], [], 0, 0
    sets = np.zeros((len(y), 3), bool)
    for f in np.unique(s0["fold"]):
        vm = s0["val_fold"] == f
        pv = softmax(s0["val_logits"][vm], 1); yv = y[s0["val_idx"][vm]]
        sc = 1 - pv[np.arange(len(yv)), yv]
        n = len(sc); qhat = np.quantile(sc, min(1, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        te = s0["fold"] == f
        sets[te] = 1 - softmax(s0["test"][te], 1) <= qhat
    sz = sets.sum(1); cov = sets[np.arange(len(y)), y]
    one = sz == 1
    print(f"alpha={alpha}: покрытие {cov.mean():.3f} (обещано >= {1 - alpha}), средний размер {sz.mean():.2f}, "
          f"одна степень у {one.mean():.1%} снимков, из них верно {cov[one].mean():.3f}; "
          f"размеры 1/2/3: {[(sz == k).sum() for k in (1, 2, 3)]}")
