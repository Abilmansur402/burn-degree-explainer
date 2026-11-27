"""Collapse the three Kaggle sets into one de-duplicated manifest."""
import collections, sys
from pathlib import Path
import imagehash, pandas as pd
from PIL import Image

root, out = Path(sys.argv[1]), Path(sys.argv[2])
EXTS = {".jpg", ".jpeg", ".png"}
HAMMING = 4
rows = []
for p in sorted(root.rglob("*")):
    if p.suffix.lower() not in EXTS:
        continue
    ds = p.relative_to(root).parts[0]
    r = dict(path=str(p), dataset=ds, sb_classes="", folder="")
    if ds.startswith("shubhambaid"):
        t = p.with_suffix(".txt")
        if t.exists():
            r["sb_classes"] = "".join(sorted({l.split()[0] for l in t.read_text(errors="ignore").splitlines() if l.strip()}))
    else:
        r["folder"] = p.parent.name
    with Image.open(p) as im:
        im = im.convert("RGB")
        r["w"], r["h"] = im.size
        r["ph"] = imagehash.phash(im)
    rows.append(r)

# union-find over perceptual hash distance
parent = list(range(len(rows)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
import numpy as np
bits = np.array([r["ph"].hash.flatten() for r in rows], dtype=np.uint8)
for i in range(len(rows)):
    d = (bits[i + 1:] != bits[i]).sum(1)
    for j in np.nonzero(d <= HAMMING)[0]:
        a, b = find(i), find(i + 1 + int(j))
        parent[a] = b
for i, r in enumerate(rows):
    r["group"] = find(i)

# empirical class-id -> folder mapping on shared images
groups = collections.defaultdict(list)
for r in rows:
    groups[r["group"]].append(r)
conf = collections.Counter()
for g in groups.values():
    sb = {r["sb_classes"] for r in g if r["sb_classes"] and len(r["sb_classes"]) == 1}
    fo = {r["folder"] for r in g if r["dataset"].startswith("fares")}
    if len(sb) == 1 and len(fo) == 1:
        conf[(next(iter(sb)), next(iter(fo)))] += 1
print("class id vs folder (groups with one label each):")
for k, v in sorted(conf.items()):
    print(" ", k, v)
pd.DataFrame([{k: v for k, v in r.items() if k != "ph"} for r in rows]).to_csv(out, index=False)
print("files", len(rows), "unique groups", len(groups))
print("group size top:", collections.Counter(len(g) for g in groups.values()).most_common(8))
