# Burn degree explainer

Estimates the degree of a skin burn (1st, 2nd or 3rd) from a photo and shows **every step** of how the answer is reached:
pixels → patches → vision transformer → pooled vector → three models → ensemble → decision with an uncertainty guarantee,
plus where on the photo the burn is and which labelled photos look most similar.

> **Research prototype, not a medical device.** All metrics measure agreement with the labels of public Kaggle datasets,
> not with a clinician's diagnosis. Do not use it to guide treatment.

The web app (Gradio, interface in Russian) runs locally on your machine; uploaded photos are not sent anywhere.

## What it does

| Step | Method |
|---|---|
| Features | Moondream 2 vision encoder (SigLIP ViT, 27 blocks), revision `2025-06-21`; top 4 blocks fine-tuned on burns |
| Classifier | mean pooling over 729 patches → LayerNorm → linear layer → softmax |
| Ensemble | 3 fine-tuned models (different inner validation splits), probabilities averaged |
| Uncertainty | split conformal prediction: a set of degrees that contains the label with probability ≥ 90% (or 95%) |
| Cautious rule | Bayes decision with a cost matrix where under-grading costs 3× more than over-grading |
| Burn location | per-patch logistic regression on frozen block-23 vectors, trained on the YOLO boxes of Skin Burn Dataset |
| Explanation | exact additive decomposition of each logit over the 729 patches, attention maps, PCA of patch vectors |
| Similar photos | k nearest neighbours by cosine similarity of the pooled vectors |

## Results

Nested cross-validation with grouped splits: near-duplicate photos (perceptual hash) never sit on both sides of a split.
1,078 unique photos with a single degree label (457 / 374 / 247).

| | Balanced accuracy |
|---|---|
| Moondream zero-shot question | 46.0% |
| ConvNeXt features + logistic regression | 72.0% |
| Frozen Moondream features + logistic regression | 77.9% |
| Fine-tuned (one model) | 79.8% |
| **Ensemble of 3** | **82.0%** (quadratic kappa 0.82) |
| Same, without removing duplicates (leaky) | 92.4% |

- Conformal set, 90% level: coverage 90.2% in repeated group-split checks; a single degree for 76% of photos, correct in 89% of those.
- Cautious rule: 3rd-degree burns graded too low drops from 15.4% to 8.5%, accuracy drops from 82.1% to 71.9%.
- Burn locator: patch AUROC 0.91, hottest patch inside the annotated box for 82% of photos, burn vs. other wounds of
  the same dataset AUROC 0.95 (at 95% sensitivity it still accepts 31% of non-burn wounds).

**Known limitations**
- Labels are web-dataset labels, not clinical ground truth. On photos from another source accuracy is about 52%.
- The degree model always answers 1, 2 or 3, even for photos that show no burn; the locator is only a hint.
- Part of the evidence comes from around the wound: with the wound painted over the ensemble still reaches 58.7%.
- Perceptual hashing misses re-cropped and mirrored copies: 28 such pairs remain among the 1,078 photos, 5 with conflicting labels.

## Quick start

```bash
git clone https://github.com/Abilmansur402/burn-degree-explainer
cd burn-degree-explainer
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/download_weights.py   # ~700 MB from the v1.0 release
python app.py                        # http://127.0.0.1:7860
```

The first run downloads Moondream 2 from Hugging Face (several GB). A GPU with 8 GB or more is recommended.

Without the photos in `data/` the app still works; only the example photos and the "similar labelled photos" thumbnails are missing.

### Run in GitHub Codespaces (no local install, CPU only)

On the repository page: **Code → Codespaces → Create codespace on main**, then in its terminal:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_weights.py
BURN_NO_BROWSER=1 python app.py
```

Codespaces offers to open port 7860 in the browser (or use the **Ports** tab). Without a GPU one photo takes a few seconds.
The first start downloads Moondream 2 and the weights, about 10–15 minutes. A codespace stops after 30 idle minutes.

Command line:

```bash
python scripts/predict.py photo.jpg
python scripts/predict.py photos_folder --csv out.csv --alpha 0.05 --rule cautious
```

`demo_pipeline.ipynb` walks through every step with figures and recomputes key steps by hand.

## Data

Photos are **not** included. Download them from Kaggle and place them like this (paths match `data/eval_set.csv`):

| Dataset | Licence | Folder |
|---|---|---|
| [Skin Burn Dataset](https://www.kaggle.com/datasets/shubhambaid/skin-burn-dataset) (shubhambaid) | CC0 | `data/shubhambaid_skin_burn/img*.jpg` + YOLO `img*.txt` |
| [burn dataset](https://www.kaggle.com/datasets/faresabbasai2022/burn-dataset) (faresabbasai2022) | Apache 2.0 | `data/faresabbasai_burn/burn dataset/{1st,2nd,3rd} degree burn/` |
| [wound_dataset](https://www.kaggle.com/datasets/yasinpratomo/wound-dataset) (yasinpratomo) | not stated | `data/yasinpratomo_wound/Wound_dataset/<Burns, Cut, ...>/` |

Many photos are web-scraped (some carry stock-photo watermarks); check the licences before reusing them.

## Reproducing

```bash
python scripts/build_manifest.py data data/files_raw.csv   # perceptual-hash duplicates (already in the repo)
python burn.py prepare                                      # data/eval_set.csv (already in the repo)
python scripts/probe.py .                                   # frozen features + logistic regression
python scripts/finetune.py .                                # nested CV, head-only vs top-4 blocks
python scripts/finetune_seeds.py .                          # 3 outer splits, per-image outputs
python scripts/improve.py .                                 # ensemble, ordinal, cost rule, conformal
python scripts/train_ensemble.py .                          # final 3 models
python scripts/calibrate_ensemble.py .                      # conformal thresholds, cost rules
python scripts/train_burn_locator.py .                      # burn locator
python scripts/retrieval_eval.py .                          # retrieval metrics (P@K, mAP, nDCG)
```

`docs/BURN_IDEAS.md` (Russian) collects the ideas, the maths behind them and what was tested.

## Repository layout

```
app.py                    Gradio app
scripts/burn_core.py      ensemble with every intermediate step kept
scripts/burn_viz.py       figures and explanations used by the app and the notebook
scripts/predict.py        batch prediction
scripts/*.py              training and evaluation (see Reproducing)
models/ensemble/          calibration.json, burn_locator.pt (weights m0-m2 and reference.npz come from the release)
results/                  logs and metrics of every experiment
demo_pipeline.ipynb       step-by-step notebook
```
