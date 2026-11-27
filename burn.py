"""Zero-shot burn assessment with Moondream on the de-duplicated Kaggle images.

  python scripts/build_manifest.py data data/files_raw.csv
  python burn.py prepare
  python burn.py run [--limit N]
  python burn.py report
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "files_raw.csv"
EVAL = ROOT / "data" / "eval_set.csv"
OUT = ROOT / "results"
PRED = OUT / "predictions.jsonl"
MODEL, REVISION = "vikhyatk/moondream2", "2025-06-21"
FOLDER_DEGREE = {"1st degree burn": 1, "2nd degree burn": 2, "3rd degree burn": 3}
PROMPTS = {
    "burn_yesno": "Does this image show a burn injury on skin? Answer only yes or no.",
    "wound_type": "What type of injury is shown? Answer with exactly one word from: "
                  "abrasion, bruise, burn, cut, ingrown nail, laceration, stab wound.",
    "degree_plain": "What degree is this burn? Answer with exactly one word: first, second, or third.",
    "degree_reversed": "What degree is this burn? Answer with exactly one word: third, second, or first.",
    "degree_clinical": "Classify this burn. First degree: red, dry, no blisters. "
                       "Second degree: blisters, moist, pink or red. "
                       "Third degree: white, brown, black, leathery or charred. "
                       "Answer with exactly one word: first, second, or third.",
}
DEGREE_PROMPTS = ["degree_plain", "degree_reversed", "degree_clinical"]


def prepare():
    df = pd.read_csv(RAW, dtype={"sb_classes": str}, keep_default_na=False)
    rows = []
    for gid, g in df.groupby("group"):
        degrees, mixed, kinds = set(), False, set()
        for r in g.itertuples():
            if r.sb_classes:
                mixed |= len(r.sb_classes) > 1
                degrees |= {int(c) + 1 for c in r.sb_classes}
                kinds.add("Burns")
            elif r.folder in FOLDER_DEGREE:
                degrees.add(FOLDER_DEGREE[r.folder])
                kinds.add("Burns")
            elif r.folder:
                kinds.add(r.folder)
        sb = g[g.sb_classes != ""]
        # the shubhambaid file is the one its YOLO boxes refer to; otherwise avoid .rf. augmented copies
        pool = sb if len(sb) else g[~g.path.str.contains(r"\.rf\.")]
        pool = pool if len(pool) else g
        rep = pool.assign(a=pool.w * pool.h).sort_values("a", ascending=False).iloc[0]
        rows.append(dict(
            group=gid, path=rep.path, n_files=len(g),
            kind="|".join(sorted(kinds)),
            is_burn=int("Burns" in kinds),
            ambiguous_kind=int(len(kinds) > 1),
            degree=next(iter(degrees)) if len(degrees) == 1 and not mixed else 0,
            degree_conflict=int(len(degrees) > 1 and not mixed),
            mixed=int(mixed),
            has_boxes=int(len(sb) > 0),
        ))
    ev = pd.DataFrame(rows)
    ev.to_csv(EVAL, index=False)
    print(ev.groupby(["is_burn", "degree"]).size())
    print("ambiguous kind", ev.ambiguous_kind.sum(), "degree conflict", ev.degree_conflict.sum(),
          "mixed", ev.mixed.sum(), "with boxes", ev.has_boxes.sum())


def run(limit):
    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM

    OUT.mkdir(exist_ok=True)
    ev = pd.read_csv(EVAL)
    ev = ev[ev.ambiguous_kind == 0]
    if limit:
        ev = ev.groupby(["is_burn", "degree"], group_keys=False).apply(
            lambda x: x.sample(min(len(x), limit), random_state=0))
    done = set()
    if PRED.exists() and not limit:
        done = {json.loads(l)["group"] for l in PRED.open(encoding="utf-8")}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": "cuda"})
    settings = {"temperature": 0, "max_tokens": 16}
    target = OUT / ("smoke.jsonl" if limit else "predictions.jsonl")
    with target.open("w" if limit else "a", encoding="utf-8") as f:
        for r in tqdm(list(ev.itertuples())):
            if r.group in done:
                continue
            enc = model.encode_image(Image.open(r.path).convert("RGB"))
            rec = {"group": int(r.group)}
            for name, q in PROMPTS.items():
                if name in DEGREE_PROMPTS and not r.is_burn:
                    continue
                rec[name] = model.query(enc, q, settings=settings)["answer"].strip()
            if r.is_burn:
                rec["boxes"] = model.detect(enc, "burn wound")["objects"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


def parse_degree(a):
    m = re.findall(r"\b(first|second|third|1st|2nd|3rd)\b", str(a).lower())
    m = {{"1st": "first", "2nd": "second", "3rd": "third"}.get(x, x) for x in m}
    return {"first": 1, "second": 2, "third": 3}[m.pop()] if len(m) == 1 else 0


def parse_yes(a):
    a = str(a).lower()
    y, n = bool(re.search(r"\byes\b", a)), bool(re.search(r"\bno\b", a))
    return 1 if y and not n else 0 if n and not y else -1


def bootstrap(fn, n, reps=2000):
    rng = np.random.default_rng(0)
    v = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return np.percentile(v, [2.5, 97.5])


def yolo_mask(path, size=256):
    m = np.zeros((size, size), bool)
    boxes = []
    for l in Path(path).with_suffix(".txt").read_text(errors="ignore").splitlines():
        if l.strip():
            _, cx, cy, w, h = map(float, l.split())
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * size):int(np.ceil(y1 * size)), int(x0 * size):int(np.ceil(x1 * size))] = True
    return m, boxes


def box_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def report():
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix

    ev = pd.read_csv(EVAL).set_index("group")
    p = pd.DataFrame([json.loads(l) for l in PRED.open(encoding="utf-8")]).drop_duplicates("group").set_index("group")
    d = ev.join(p, how="inner")
    res = {"n_images": len(d), "n_burn": int(d.is_burn.sum()), "n_other_wound": int((1 - d.is_burn).sum())}

    y = d.is_burn.to_numpy()
    yn = d.burn_yesno.map(parse_yes).to_numpy()
    res["burn_yesno"] = {
        "unparsed": int((yn < 0).sum()),
        "sensitivity": float(((yn == 1) & (y == 1)).sum() / (y == 1).sum()),
        "specificity": float(((yn == 0) & (y == 0)).sum() / (y == 0).sum()),
        "balanced_accuracy": float(balanced_accuracy_score(y, yn == 1)),
    }
    wt = d.wound_type.astype(str).str.lower().str.contains(r"\bburn").astype(int).to_numpy()
    res["wound_type_burn"] = {
        "sensitivity": float(wt[y == 1].mean()), "specificity": float(1 - wt[y == 0].mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, wt)),
        "answers": d.wound_type.astype(str).str.lower().value_counts().head(12).to_dict(),
    }

    g = d[d.degree > 0]
    t = g.degree.to_numpy()
    res["degree_n"] = {int(k): int(v) for k, v in g.degree.value_counts().sort_index().items()}
    res["majority_accuracy"] = float(g.degree.value_counts(normalize=True).max())
    for name in DEGREE_PROMPTS:
        a = g[name].map(parse_degree).to_numpy()
        lo, hi = bootstrap(lambda i: balanced_accuracy_score(t[i], a[i]), len(t))
        res[name] = {
            "unparsed": int((a == 0).sum()),
            "accuracy": float((a == t).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(t, a)),
            "balanced_accuracy_ci95": [float(lo), float(hi)],
            "kappa_quadratic": float(cohen_kappa_score(t, a, weights="quadratic", labels=[1, 2, 3])),
            "pred_share": {int(k): float((a == k).mean()) for k in (0, 1, 2, 3)},
            "confusion_rows_true_cols_0123": confusion_matrix(t, a, labels=[0, 1, 2, 3])[1:].tolist(),
        }
    pa = np.stack([g[n].map(parse_degree).to_numpy() for n in DEGREE_PROMPTS])
    res["degree_plain_vs_reversed_agreement"] = float((pa[0] == pa[1]).mean())

    b = d[(d.has_boxes == 1) & d.boxes.notna()]
    ious, hit, gt_n, none, n_pred = [], 0, 0, 0, []
    for r in b.itertuples():
        m, gt = yolo_mask(r.path)
        if not gt:
            continue
        pred = [tuple(min(max(o[k], 0.0), 1.0) for k in ("x_min", "y_min", "x_max", "y_max")) for o in r.boxes]
        n_pred.append(len(pred))
        none += not pred
        pm = np.zeros_like(m)
        s = m.shape[0]
        for x0, y0, x1, y1 in pred:
            pm[int(y0 * s):int(np.ceil(y1 * s)), int(x0 * s):int(np.ceil(x1 * s))] = True
        ious.append((m & pm).sum() / max((m | pm).sum(), 1))
        gt_n += len(gt)
        hit += sum(any(box_iou(a, c) >= 0.5 for c in pred) for a in gt)
    res["detect"] = {
        "images": len(ious), "no_detection": int(none), "mean_boxes": float(np.mean(n_pred)),
        "mean_union_iou": float(np.mean(ious)), "median_union_iou": float(np.median(ious)),
        "gt_box_recall_iou50": float(hit / gt_n),
    }
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "report"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"prepare": prepare, "run": lambda: run(a.limit), "report": report}[a.cmd]()
