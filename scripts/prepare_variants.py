"""Find text with OCR and fix the random control boxes, once, for every image with a single degree.

  python scripts/prepare_variants.py .
Writes results/variant_inputs.json: one record per image with wound boxes, control boxes and text boxes.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from tqdm import tqdm

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import burn
import variants

ROOT = Path(sys.argv[1])
ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
sub = ev[ev.degree > 0].reset_index(drop=True)
ocr = RapidOCR()
rng = np.random.default_rng(0)
out = []
for r in tqdm(list(sub.itertuples())):
    path = str(ROOT / r.path.replace("\\", "/"))
    im = Image.open(path).convert("RGB")
    w, h = im.size
    # small photos are enlarged, otherwise OCR misses thin watermark text
    k = max(1.0, 900 / max(w, h))
    res, _ = ocr(np.array(im.resize((int(w * k), int(h * k)), Image.BICUBIC))[:, :, ::-1])
    text = []
    for quad, s, score in res or []:
        q = np.array(quad, float)
        text.append(dict(box=[q[:, 0].min() / (w * k), q[:, 1].min() / (h * k), q[:, 0].max() / (w * k), q[:, 1].max() / (h * k)],
                         text=s, score=float(score)))
    boxes = burn.yolo_mask(path)[1] if r.has_boxes else []
    rec = dict(group=int(r.group), degree=int(r.degree), boxes=[list(b) for b in boxes], text=text)
    if boxes:
        moved, overlap = variants.elsewhere(boxes, rng)
        rec.update(control=[list(b) for b in moved], control_overlap=overlap)
    out.append(rec)
(ROOT / "results" / "variant_inputs.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print("images", len(out), "with boxes", sum(bool(r["boxes"]) for r in out), "with text", sum(bool(r["text"]) for r in out))
