"""Frozen Moondream features of the edited photos, same extraction as scripts/probe.py.

  python scripts/variant_features.py .
Writes results/features_variant_<kind>.npy, rows of NaN where a photo has no such variant.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import variants

ROOT = Path(sys.argv[1])
ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
ev["path"] = ev.path.str.replace("\\", "/", regex=False)
sub = ev[ev.degree > 0].reset_index(drop=True)
inp = json.loads((ROOT / "results" / "variant_inputs.json").read_text(encoding="utf-8"))

from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True,
                                         dtype=torch.bfloat16, device_map={"": "cuda"}).model
feats = {k: np.full((len(sub), 2048), np.nan, np.float32) for k in variants.KINDS}
enc = lambda im: m._run_vision_encoder(im).float().mean(0).cpu().numpy()
with torch.inference_mode():
    for i, (p, r) in enumerate(tqdm(list(zip(sub.path, inp)), mininterval=30)):
        im = Image.open(ROOT / p).convert("RGB")
        if r["boxes"]:
            feats["wound_hidden"][i] = enc(variants.paint(im, r["boxes"]))
            feats["random_hidden"][i] = enc(variants.paint(im, r["control"]))
            feats["crop"][i] = enc(variants.crop(im, r["boxes"]))
        if r["text"]:
            feats["text_masked"][i] = enc(variants.paint(im, [t["box"] for t in r["text"]]))
for k, v in feats.items():
    np.save(ROOT / "results" / f"features_variant_{k}.npy", v)
print("saved", {k: int((~np.isnan(v[:, 0])).sum()) for k, v in feats.items()})
