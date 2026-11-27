"""Predict the burn degree for new photos with the 3-model ensemble (models/ensemble/m0..m2.pt).

  python scripts/predict.py photo.jpg
  python scripts/predict.py photos_folder --csv out.csv
  python scripts/predict.py photos_folder --alpha 0.05 --rule cautious

Columns:
  degree       most likely degree under the ensemble (mean of three models' probabilities)
  p1, p2, p3   ensemble probabilities
  set          conformal set: contains the Kaggle label with probability >= 1 - alpha (checked out of fold)
  cautious     degree chosen when under-estimating costs 3x more than over-estimating
  agree        how many of the three models name the same degree as the ensemble
  typical      share of labelled photos whose nearest other photo is less similar than this one's nearest;
               near 0 means unlike anything in training (maybe not a burn)

The model always answers 1, 2 or 3 and cannot say "this is not a burn".
Research prototype, not a medical device. Its answers must not guide treatment.
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).parent))
import burn_core

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(target):
    p = Path(target)
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
    if p.is_file():
        return [p]
    sys.exit(f"Не найдено: {target}")


def main():
    ap = argparse.ArgumentParser(description="Степень ожога по фото (исследовательский прототип, не медицинский инструмент)")
    ap.add_argument("target", help="файл или папка со снимками")
    ap.add_argument("--csv", help="сохранить результат в CSV")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.10, choices=[0.10, 0.05], help="1 - гарантия покрытия конформного множества")
    ap.add_argument("--rule", default="standard", choices=["standard", "cautious"], help="правило для столбца degree")
    a = ap.parse_args()

    paths = find_images(a.target)
    if not paths:
        sys.exit(f"В папке нет снимков: {a.target}")
    ens = burn_core.BurnEnsemble()
    rows, batch, names = [], [], []

    def flush():
        if not batch:
            return
        P, feats = ens.predict_batch(torch.stack(batch))
        _, _, _, pct, _ = ens.similar(feats)
        for j, n in enumerate(names):
            p = P[:, j].mean(0)
            d = ens.decide(p, a.alpha, a.rule)
            c = ens.decide(p, a.alpha, "cautious")
            top = int(p.argmax())
            rows.append(dict(file=str(n), degree=burn_core.DEGREES[d["rule_choice"]],
                             **{f"p{k}": round(float(v), 3) for k, v in zip(burn_core.DEGREES, p)},
                             set="{" + ",".join(map(str, d["set"])) + "}", cautious=burn_core.DEGREES[c["rule_choice"]],
                             agree=f"{int((P[:, j].argmax(1) == top).sum())}/{len(P)}", typical=round(float(pct[j]), 3)))
        batch.clear()
        names.clear()

    for p in paths:
        try:
            batch.append(burn_core.to_input(Image.open(p))[1])
        except (UnidentifiedImageError, OSError) as e:
            rows.append(dict(file=str(p), error=str(e)))
            continue
        names.append(p)
        if len(batch) >= a.batch:
            flush()
    flush()

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nset: множество степеней, которое содержит верную (по разметке Kaggle) с вероятностью >= {1 - a.alpha:.0%}.")
    print("Исследовательский прототип: ответ нельзя использовать для лечения. Модель всегда называет степень, даже если на снимке нет ожога.")
    if a.csv:
        df.to_csv(a.csv, index=False, encoding="utf-8-sig")
        print("Сохранено:", a.csv)


if __name__ == "__main__":
    main()
