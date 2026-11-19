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

```
configs/                    one YAML per training run (inherit from base.yaml)
  base.yaml                 shared defaults: paths, augmentation, sampler, optimiser, W&B
  unet_r34.yaml             U-Net + ImageNet ResNet-34, sigmoid
  unet_effb3_x2.yaml        U-Net + ImageNet EfficientNet-b3, softmax, 2x input
  segformer_b2*.yaml        SegFormer mit-b2 variants (1x, 2x, 2.5x, 2x + per-pair Dice)
  ensembles/                inference configs: which checkpoints, blend weights, thresholds
src/defect_seg/             the library (imported by scripts and notebooks)
  data/                     rle.py · dataset.py · split.py · sampling.py
  models/                   smp_models.py (U-Net/FPN/...) · segformer.py · build_model / load_checkpoint
  losses.py                 BCE+Dice variants, focal-Tversky, competition surrogate, CE+Dice, CE+pair-Dice
  metrics.py                competition score + per-class Dice / precision / recall / F1 / IoU
  engine.py                 train_one_epoch, evaluate, schedulers, EMA
  postprocess.py            threshold tuning, small-component removal, blending
  inference.py              ensemble loading and probability blending
  tracking.py               W&B init (Kaggle secret lookup)
  utils.py                  seeding, device, YAML config loading
scripts/                    entry points (one job each)
  make_splits.py            preprocessing: fixed stratified split + per-image summary
  train.py                  train one config
  predict.py                submission.csv, or score the same pipeline on validation (--split val)
  tune_postprocess.py       tune per-class thresholds and the softmax/sigmoid blend on validation
  upload_kaggle_model.py    push a run folder to Kaggle Models
notebooks/                  original experiment notebooks (see notebooks/README.md)
  exploration/ milestones/ experiments/ kaggle/
reports/                    report, figures, run histories, tuning results
tests/                      fast CPU tests (python -m pytest tests -q)
data/                       not committed: data/raw/public/{train.csv, train/, test/, sample_submission.csv}
checkpoints/                not committed: one folder per run
```

## Setup

```bash
uv sync                     # or: pip install -r requirements.txt
kaggle competitions download -c industrial-surface-defect-detection -p data/raw && unzip ...  # -> data/raw/public
python scripts/make_splits.py --data-dir data/raw/public --out data/splits
python -m pytest tests -q
```

## Train

```bash
python scripts/train.py --config configs/segformer_b2_x2_pairdice.yaml
# any value can be overridden:
python scripts/train.py --config configs/unet_r34.yaml --set optim.epochs=5 data.batch_size=4
```

Each run writes `checkpoints/<run_name>/` (config.yaml, best.pth, last.pth, history.csv,
final_metrics.json) and logs every epoch to W&B.

**On Kaggle** (GPU notebook, internet on, secret `WANDB_API` set), with this repo attached as a dataset or cloned:

```bash
python scripts/train.py --config configs/segformer_b2_x2_pairdice.yaml --set \
  paths.data_dir=/kaggle/input/competitions/industrial-surface-defect-detection/public \
  paths.output_dir=/kaggle/working/checkpoints paths.split_dir=null
```

## Inference

```bash
python scripts/predict.py --config configs/ensembles/best_lb.yaml              # -> submission.csv
python scripts/predict.py --config configs/ensembles/best_lb.yaml --split val  # same pipeline, val score
python scripts/tune_postprocess.py --config configs/ensembles/best_lb.yaml --blend-grid 0.5 0.6 0.7 0.8 0.9 1.0
```

## Models and results (validation split, 2,279 images)

| Model | Head | Input | Loss | Best val score |
|---|---|---|---|---|
| U-Net + ResNet-34 (ImageNet) | sigmoid | 1× | BCE + Dice | see W&B |
| U-Net + EfficientNet-b3 (ImageNet) | softmax | 2× | CE + Dice | 0.7174 |
| SegFormer mit-b2 | softmax | 1× | CE + Dice | 0.7199 |
| SegFormer mit-b2 | softmax | 2× | CE + Dice | 0.7410 |
| SegFormer mit-b2 | softmax | 2.5× | CE + Dice | 0.7431 |
| SegFormer mit-b2 | softmax | 2× | CE + per-pair Dice | **0.7540** |
| Ensemble (2 SegFormers + 2 U-Nets, 0.7/0.3 blend, flip TTA) | — | — | — | best public LB |

The validation split is stratified on the defect-combination of each image (80/20, seed 42) and is
identical across every run.
