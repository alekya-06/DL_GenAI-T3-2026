# Industrial Surface Defect Segmentation

**Course:** Deep Learning & Generative AI Project (BS Data Science, T3-2026)
**Student:** Alekya Duvvuri · 24f2000039
**Kaggle:** industrial-surface-defect-detection · **W&B:** [24f2000039-dlgenai-project/24f2000039-t32026](https://wandb.ai/24f2000039-dlgenai-project/24f2000039-t32026)

Pixel-level segmentation of four defect types (A–D) on 128×800 grayscale steel-strip images
(stored as RGB JPEGs). Labels are column-major RLE masks, and an image can carry several defect
types (never on the same pixel). Scoring:

```
score = 0.70 · ForegroundDice + 0.20 · FalsePositiveScore + 0.10 · EmptyAccuracy
```

## Repository layout

Training and inference live in the notebooks (they run on Kaggle GPUs). Shared code that the
notebooks import lives in `src/defect_seg/`.

```
notebooks/
  exploration/              01_eda.ipynb: dataset analysis (class balance, empty images, mask areas)
  from_scratch/             U-Net written from scratch (no pretrained weights): training + inference
  pretrained_models/        pretrained U-Net (ResNet-34, EfficientNet-B3) and SegFormer (mit-b0/b2):
                            training and submission notebooks
  ensemble/                 blending the SegFormer and U-Net probabilities, flip TTA, submission
src/defect_seg/             shared helpers
  data.py                   fixed stratified split, area-aware sampler weights, dataset + augmentation
  losses.py                 CE + Dice, CE + per-pair Dice, BCE + Dice
  utils.py                  seeding, RLE encode/decode, Dice/IoU, competition score, TTA, small-component filter
tests/                      fast CPU tests (python -m pytest tests -q)
data/                       not committed: Kaggle competition files (train.csv, train/, test/)
checkpoints/                not committed: saved model weights
```

## Setup

```bash
uv sync                     # or: pip install -r requirements.txt
python -m pytest tests -q   # sanity-check the shared code
```

Download the competition data from Kaggle into `data/`. On Kaggle the data is already mounted
under `/kaggle/input/`. For W&B logging on Kaggle, add a secret named `WANDB_API`.

## How to run

1. **EDA:** `notebooks/exploration/01_eda.ipynb`
2. **Model 1, from scratch:** train with the notebook in `notebooks/from_scratch/`, then run its
   inference notebook with the saved checkpoint.
3. **Model 2, pretrained:** train a U-Net or SegFormer from `notebooks/pretrained_models/`.
4. **Model 3, ensemble:** `notebooks/ensemble/` loads the trained checkpoints, blends their
   probabilities and writes `submission.csv`.

All runs use the same validation split (stratified on each image's defect combination, 80/20,
seed 42), so scores are comparable. Every training run logs to the W&B project above.

## Models and results (validation split, 2,279 images)

| Model | Head | Input | Loss | Best val score |
|---|---|---|---|---|
| U-Net from scratch (no pretraining) | softmax | 1× | CE + per-pair Dice | see W&B |
| U-Net + ResNet-34 (ImageNet) | sigmoid | 1× | BCE + Dice | see W&B |
| U-Net + EfficientNet-B3 (ImageNet) | softmax | 2× | CE + Dice | 0.7174 |
| SegFormer mit-b2 | softmax | 1× | CE + Dice | 0.7199 |
| SegFormer mit-b2 | softmax | 2× | CE + Dice | 0.7410 |
| SegFormer mit-b2 | softmax | 2.5× | CE + Dice | 0.7431 |
| SegFormer mit-b2 | softmax | 2× | CE + per-pair Dice | 0.7540 |
| SegFormer mit-b2 + stronger augmentation | softmax | 2× | CE + per-pair Dice | **0.7608** |
| Ensemble (SegFormers + U-Net, 0.7/0.3 blend, flip TTA) | none | none | none | best public LB |

Key findings: per-pair Dice beats batch Dice for this metric, larger input helps the 1/4-resolution
SegFormer output, and the ensemble blends softmax SegFormer probabilities (background channel
dropped) with sigmoid U-Net probabilities.