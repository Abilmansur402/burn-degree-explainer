import collections, hashlib, sys
from pathlib import Path
from PIL import Image
import imagehash

root = Path(sys.argv[1])
exts = {".jpg", ".jpeg", ".png"}
sb = root / "shubhambaid_skin_burn"
files = [p for p in sb.rglob("*") if p.is_file()]
imgs = {p.stem: p for p in files if p.suffix.lower() in exts}
txts = {p.stem: p for p in files if p.suffix.lower() == ".txt"}
print("sb dirs:", sorted({str(p.parent.relative_to(sb)) for p in files})[:10])
print("sb non-numbered txt:", [s for s in txts if not s.startswith("img")][:10])
print("images w/o label:", len(set(imgs) - set(txts)), "labels w/o image:", len(set(txts) - set(imgs)))
cls_box = collections.Counter(); per_img = collections.Counter(); bad = 0; empty = 0; multi = 0
for s in set(imgs) & set(txts):
    rows = [l.split() for l in txts[s].read_text(errors="ignore").splitlines() if l.strip()]
    if not rows: empty += 1; continue
    if any(len(r) != 5 for r in rows): bad += 1
    c = {r[0] for r in rows}
    if len(c) > 1: multi += 1
    for r in rows: cls_box[r[0]] += 1
    per_img[tuple(sorted(c))] += 1
print("box classes:", cls_box); print("img class sets:", per_img.most_common(10))
print("empty:", empty, "malformed:", bad, "mixed-class imgs:", multi)

rows = []
broken = 0
for p in root.rglob("*"):
    if p.suffix.lower() not in exts: continue
    try:
        with Image.open(p) as im:
            im = im.convert("RGB"); w, h = im.size
            ph = imagehash.phash(im)
    except Exception as e:
        broken += 1; print("broken", p, e); continue
    rows.append((p, hashlib.md5(p.read_bytes()).hexdigest(), ph, w, h))
print("images:", len(rows), "broken:", broken)
ws = sorted(min(r[3], r[4]) for r in rows); print("min-side p5/median/p95:", ws[len(ws)//20], ws[len(ws)//2], ws[-len(ws)//20])
ds = lambda p: p.relative_to(root).parts[0]
print("exact dup groups:")
g = collections.defaultdict(list)
for r in rows: g[r[1]].append(r[0])
dup = [v for v in g.values() if len(v) > 1]
print(" groups", len(dup), "extra files", sum(len(v) - 1 for v in dup))
print(" cross-dataset groups", sum(len({ds(p) for p in v}) > 1 for v in dup))
print(" cross-class groups (fares)", sum(len({p.parent.name for p in v if ds(p).startswith('fares')}) > 1 for v in dup))
g = collections.defaultdict(list)
for r in rows: g[str(r[2])].append(r[0])
dup = [v for v in g.values() if len(v) > 1]
print("phash-identical groups", len(dup), "extra files", sum(len(v) - 1 for v in dup))
print(" cross-dataset", sum(len({ds(p) for p in v}) > 1 for v in dup))
print(" cross-class fares", sum(len({p.parent.name for p in v if ds(p).startswith('fares')}) > 1 for v in dup))
names = collections.Counter()
for r in rows:
    if ds(r[0]).startswith("fares"):
        n = r[0].name.lower()
        names["gettyimages" if "gettyimages" in n else "shutterstock" if "shutterstock" in n else "istock" if "istock" in n else "other"] += 1
print("fares filename sources:", names)
