# Industrial Surface Defect Segmentation

**Course:** Deep Learning & Generative AI project (BS Data Science, T3-2026)
**Student:** Alekya Duvvuri (24f2000039)
**Kaggle competition:** `industrial-surface-defect-detection`
**Weights & Biases:** [24f2000039-dlgenai-project / 24f2000039-t32026](https://wandb.ai/24f2000039-dlgenai-project/24f2000039-t32026)
**Report:** [`reports/Industrial_Defect_Segmentation_Report.pdf`](reports/Industrial_Defect_Segmentation_Report.pdf)

Pixel-level segmentation of four defect types (A to D) on 128 x 800 steel-strip images (stored as RGB
JPEGs). Masks are column-major RLE strings. An image can contain several defect types, but they never
share a pixel. Each (image, defect) pair needs its own mask, empty if the defect is absent.

```
score = 0.70 x foreground Dice (non-empty pairs) + 0.20 x false-positive score + 0.10 x empty accuracy
```

Predicting nothing scores 0.30. The course cut-off is 0.65.

## Results

| Model | Public Kaggle score |
|---|---|
| **Final: two SegFormer-b2 (pair-Dice 2x; pair-Dice 2x + strong augmentation), averaged softmax, flip TTA, 50 px filter** | **0.71321** |
| Single SegFormer-b2, pair-Dice 2x, strong augmentation (flip TTA, 50 px filter) | 0.69575 |
| U-Net from scratch (4 encoder / 4 decoder levels, CE + pair-Dice) | 0.62260 |
| U-Net ResNet-34 (ImageNet), BCE + Dice, no augmentation | 0.58779 |

Validation score of the final model: 0.7691 (0.7708 with the 50 px filter) on the 2,279-image validation
split. Validation scores run about 0.05 to 0.06 above the leaderboard for the best models; the cause was
not isolated. Full tables (individual models, ensembles, component scores, error analysis) are in the report.

## Repository layout

```
notebooks/                 what to read, in order
  01_exploration/          data loading, RLE decoding, EDA
  02_milestones/           milestone notebooks
  03_from_scratch/         U-Net written with torch.nn layers, random init
  04_pretrained/           SegFormer-b2 with strong augmentation (final single model)
  05_ensemble/             final two-SegFormer ensemble
  06_analysis/             error analysis and ensemble comparison
  legacy/                  earlier experiments and old training code (src/, configs/), kept for history
reports/                   the project report (PDF and Word)
app/app.py                 Streamlit dashboard (local)
scripts/download_models.py fetches the trained checkpoints from Kaggle Models
weights/                   downloaded checkpoints (not in git)
data/                      competition data (not in git)
checkpoints/               training outputs (not in git)
pyproject.toml, uv.lock    dependencies (source of truth)
requirements.txt           generated from pyproject.toml
```

## The three kinds of model

- **From scratch** (`notebooks/03_from_scratch`): a U-Net of about 7.8 million parameters built only from
  `torch.nn` layers (He-normal initialisation, bottleneck dropout 0.1), trained with CE + pair-Dice, area-aware
  sampling and a 5-class softmax head.
- **Pretrained** (`notebooks/04_pretrained`): SegFormer (MiT-b2, ImageNet encoder) with a new 5-class
  softmax head, input upscaled 2x inside the model, trained with CE + per-pair Dice and strong augmentation.
  U-Nets with ResNet-34 and EfficientNet-B3 encoders (smp library) were also trained.
- **Ensemble** (`notebooks/05_ensemble`): two SegFormer-b2 networks that differ in loss history and
  augmentation, averaged at the probability level. No U-Net improved the ensemble on validation.

## Pipeline

1. Split image ids 80/20 (stratified on the defect-presence pattern, seed 42): 9,114 train, 2,279 validation.
2. Train with area-aware sampling (A and B images and small components get higher sampling weight),
   AdamW and a cosine schedule.
3. Inference: run every model on the image and on its horizontal mirror, average the 5-class softmax
   probabilities, take the argmax per pixel, drop any defect with fewer than 50 pixels (pair-level filter),
   and encode each (image, defect) mask as column-major RLE.

## Setup

```bash
uv sync                      # installs from pyproject.toml / uv.lock
# or: pip install -r requirements.txt
```

Competition data goes in `data/raw/public/` (`train.csv`, `train/`, `test/`). On Kaggle the notebooks read
it from `/kaggle/input/competitions/industrial-surface-defect-detection/public`.

## Dashboard (local)

```bash
python scripts/download_models.py        # one-off; needs Kaggle credentials (~/.kaggle/kaggle.json)
streamlit run app/app.py
```

Upload a strip image (800 x 128). The app reports whether a defect is present, which types (A to D),
and outlines them on the image. It uses both final SegFormer-b2 checkpoints and the same
post-processing as the Kaggle submission. Run both commands from the repository root.

## Reproducibility

- Seed 42 everywhere; the validation split is identical across all runs.
- Most training runs are logged to W&B with its configuration. Ensemble and post-processing experiments
  were evaluated in notebooks on saved checkpoints and are not separate W&B runs.
- Kaggle scores come from the public leaderboard submission log (Appendix A of the report).

## Notes

- Large files are not stored in git. `weights/`, `data/` and `checkpoints/` are ignored; checkpoints come from
  Kaggle Models via `scripts/download_models.py`.
- The older training scripts and YAML configs (`src/`, `configs/`) are in `notebooks/legacy/`. The current
  notebooks do not import from them.