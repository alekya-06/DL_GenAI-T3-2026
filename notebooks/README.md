# Notebooks

The notebooks are the **original experiment record**, kept with their outputs as evidence of
what was run and when. New training and inference go through `scripts/` + `configs/`, which
reuse the code in `src/defect_seg/`.

| Folder | Notebook | What it is | Script + config that reproduce it |
|---|---|---|---|
| exploration | `01_eda.ipynb` | Class balance, defect areas, overlap check (zero pixel overlap → softmax is valid), intensity/texture stats | `scripts/make_splits.py` (split + per-image summary) |
| milestones | `milestone3_transfer_learning.ipynb` | Scratch vs ImageNet encoder, ResNet-34 vs EfficientNet-b0 | — |
| milestones | `milestone4_training_improvements.ipynb` | Sampler weights, warm-up/cosine, early stopping, AMP memory, metric analysis | — |
| experiments | `unet_r34_train.ipynb` | U-Net ResNet-34, sigmoid (runs v1–v8) | `configs/unet_r34.yaml` |
| experiments | `unet_effb3_x2_train.ipynb` | U-Net EfficientNet-b3, softmax, 2× input (Kaggle) | `configs/unet_effb3_x2.yaml` |
| experiments | `segformer_train_local.ipynb` | SegFormer mit-b2, softmax, 1× (local, MPS) | `configs/segformer_b2.yaml` |
| experiments | `segformer_b2_x2p5_train.ipynb` | SegFormer mit-b2, 2.5× input (Kaggle) | `configs/segformer_b2_x2p5.yaml` |
| experiments | `segformer_b2_x2_pairdice_train.ipynb` | SegFormer mit-b2, 2×, CE + per-pair Dice (Kaggle) — best single model | `configs/segformer_b2_x2_pairdice.yaml` |
| kaggle | `inference_unet_r34.ipynb` | First U-Net submission | `configs/ensembles/single_unet_r34.yaml` |
| kaggle | `submission_segformer_b0_softmax.ipynb`, `submission_segformer_b0_sigmoid.ipynb` | Early SegFormer mit-b0 submissions | — |
| kaggle | `ensemble_best_lb.ipynb` | Best leaderboard submission | `configs/ensembles/best_lb.yaml` |
| kaggle | `ensemble_second_best_lb.ipynb` | Same ensemble with the 2× CE+Dice SegFormer instead of pairdice | `configs/ensembles/second_best_lb.yaml` |

Known gaps in the original notebooks (fixed in the scripts):
- `segformer_train_local.ipynb` imports `ipynb.fs.defs.val_diagnostics`, which is not in the repo.
- `milestone4_training_improvements.ipynb` calls `train_run(...)` without the defining cell.
- In `ensemble_best_lb.ipynb` the 2× SegFormer (`softmax_old`) is loaded but not used.
