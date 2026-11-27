"""Edited copies of a burn photo, used to test what the model relies on.

  wound_hidden   the annotated burn boxes are painted over
  random_hidden  control: boxes of the same size are painted over elsewhere
  crop           only the annotated burn area is kept
  text_masked    text found by OCR is painted over

Paint is the mean colour of the photo outside the painted area, so a painted patch adds no sharp new signal.
Boxes are normalised (x0, y0, x1, y1).
"""
import numpy as np
from PIL import Image

KINDS = ("wound_hidden", "random_hidden", "crop", "text_masked")


def _mask(boxes, w, h):
    m = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = True
    return m


def paint(im, boxes):
    a = np.array(im.convert("RGB"))
    m = _mask(boxes, a.shape[1], a.shape[0])
    if m.any():
        a[m] = a[~m].mean(0) if (~m).any() else a.mean((0, 1))
    return Image.fromarray(a)


def elsewhere(boxes, rng, tries=200):
    """Same-sized boxes moved away from the originals. Returns the boxes and the share of them still on the wound."""
    target = _mask(boxes, 256, 256)
    best, best_overlap = None, 2.0
    for _ in range(tries):
        cand = []
        for x0, y0, x1, y1 in boxes:
            w, h = x1 - x0, y1 - y0
            nx, ny = rng.uniform(0, max(1 - w, 1e-6)), rng.uniform(0, max(1 - h, 1e-6))
            cand.append((nx, ny, nx + w, ny + h))
        m = _mask(cand, 256, 256)
        overlap = (m & target).sum() / max(m.sum(), 1)
        if overlap < best_overlap:
            best, best_overlap = cand, overlap
        if overlap == 0:
            break
    return best, float(best_overlap)


def crop(im, boxes, margin=0.1):
    w, h = im.size
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    box = (max(0, (x0 - mx) * w), max(0, (y0 - my) * h), min(w, (x1 + mx) * w), min(h, (y1 + my) * h))
    return im.convert("RGB").crop(tuple(int(round(v)) for v in box))
