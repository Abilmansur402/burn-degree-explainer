"""Linear probe: a trained last layer on frozen image features, 5-fold grouped CV."""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from splits import loose_groups

ROOT = Path(sys.argv[1])
OUT = ROOT / "results"
ev = pd.read_csv(ROOT / "data" / "eval_set.csv")


def moondream_features():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).model
    out = []
    with torch.inference_mode():
        for p in tqdm(ev.path, desc="moondream"):
            f = m._run_vision_encoder(Image.open(p).convert("RGB")).float()
            out.append(f.mean(0).cpu().numpy())
    del m
    torch.cuda.empty_cache()
    return np.stack(out)


def convnext_features():
    from torchvision.models import ConvNeXt_Base_Weights, convnext_base
    w = ConvNeXt_Base_Weights.IMAGENET1K_V1
    m = convnext_base(weights=w).cuda().eval()
    m.classifier[2] = torch.nn.Identity()
    t = w.transforms()
    out = []
    with torch.inference_mode():
        for p in tqdm(ev.path, desc="convnext"):
            out.append(m(t(Image.open(p).convert("RGB"))[None].cuda())[0].cpu().numpy())
    return np.stack(out)


def cached(name, fn):
    f = OUT / f"features_{name}.npy"
    if not f.exists():
        np.save(f, fn())
    return np.load(f)


def cv(X, y, groups, seeds=(0, 1, 2)):
    bal, acc, kap, conf = [], [], [], 0
    labels = sorted(set(y))
    for s in seeds:
        pred = np.zeros_like(y)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
            pred[te] = clf.fit(X[tr], y[tr]).predict(X[te])
        bal.append(balanced_accuracy_score(y, pred))
        acc.append(float((pred == y).mean()))
        kap.append(cohen_kappa_score(y, pred, weights="quadratic"))
        conf = conf + confusion_matrix(y, pred, labels=labels)
    rec = (np.diag(conf) / conf.sum(1)).round(3).tolist()
    return dict(balanced_accuracy=round(float(np.mean(bal)), 3), balanced_sd=round(float(np.std(bal)), 3),
                accuracy=round(float(np.mean(acc)), 3), kappa_quadratic=round(float(np.mean(kap)), 3),
                recall_per_class=rec, confusion_3seeds=conf.tolist())


feats = {"moondream": cached("moondream", moondream_features), "convnext": cached("convnext", convnext_features)}
g = loose_groups(ev.path)
print("loose groups", len(set(g)), "of", len(g))
mask = (ev.degree > 0).to_numpy()
res = {"loose_groups": len(set(g))}
for name, X in feats.items():
    res[name] = {
        "degree": cv(X[mask], ev.degree.to_numpy()[mask], g[mask]),
        "burn_vs_wound": cv(X, ev.is_burn.to_numpy(), g),
    }
rng = np.random.default_rng(0)
shuf = ev.degree.to_numpy()[mask].copy()
rng.shuffle(shuf)
res["shuffled_labels_check"] = cv(feats["moondream"][mask], shuf, g[mask], seeds=(0,))
(OUT / "probe_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=1))
