import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bal
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.optimize import curve_fit
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "scripts")); os.chdir(ROOT)
from splits import loose_groups
ev = pd.read_csv("data/eval_set.csv"); m = (ev.degree > 0).to_numpy()
y = ev.degree.to_numpy()[m]; g = loose_groups(ev.path[m].tolist()); X = np.load("results/features_moondream.npy")[m]
fr = [0.15, 0.25, 0.4, 0.6, 0.8, 1.0]; res = {f: [] for f in fr}
for seed in range(3):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        rng = np.random.default_rng(seed)
        for f in fr:
            sub = rng.choice(tr, int(len(tr) * f), replace=False)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")).fit(X[sub], y[sub])
            res[f].append(bal(y[te], clf.predict(X[te])))
n = np.array([int(862 * f) for f in fr]); a = np.array([np.mean(res[f]) for f in fr])
for ni, ai, f in zip(n, a, fr): print(f"обучающих снимков {ni:4d}: bal {ai:.3f} ± {np.std(res[f]):.3f}")
pw = lambda n, ainf, b, c: ainf - b * n ** (-c)
p, _ = curve_fit(pw, n, a, p0=[0.85, 1, 0.5], maxfev=20000)
print("степенной закон a(n) = a_inf - b*n^-c:", np.round(p, 3))
for N in (862, 2000, 5000, 10000): print(f"  прогноз при {N} снимках: {pw(N, *p):.3f}")
