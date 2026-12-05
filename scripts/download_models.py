"""Download the two final SegFormer-b2 checkpoints from Kaggle Models into ./weights/

Setup (once):  pip install kagglehub
Auth (one of):
  - put kaggle.json in ~/.kaggle/ (Kaggle > Settings > API > Create New Token), or
  - export KAGGLE_USERNAME=... KAGGLE_KEY=...
Run:  python download_models.py
"""
import shutil
from pathlib import Path
import kagglehub

OUT = Path("weights"); OUT.mkdir(exist_ok=True)

MODELS = {
    "sm2x_ppdl": dict(
        handle="alekyaduvvuri/segformer-softmax-mit-b2-x2-pairdice/pytorch/cos20/1",
        pattern="best_segformer_softmax_mit-b2_kaggle_cos20_x2_pairdice.pth"),
    "sm2x_aug": dict(
        handle="alekyaduvvuri/segformer-softmax-mit-b2-x2-pairdice-aug/pytorch/cos20/1",
        pattern="best_segformer_softmax_mit-b2_kaggle_cos20_x2_pairdice_stronger_aug.pth"),
}

for name, cfg in MODELS.items():
    dest = OUT / cfg["pattern"]
    if dest.exists():
        print(f"{name}: already have {dest}"); continue
    print(f"{name}: downloading {cfg['handle']} ...")
    folder = Path(kagglehub.model_download(cfg["handle"]))
    hits = list(folder.rglob(cfg["pattern"]))
    if not hits:
        raise FileNotFoundError(f"{cfg['pattern']} not found in {folder}; files there: "
                                f"{[p.name for p in folder.rglob('*') if p.is_file()]}")
    shutil.copy(hits[0], dest)
    print(f"{name}: saved {dest} ({dest.stat().st_size / 1e6:.0f} MB)")

print("Done. Files in weights/:", sorted(p.name for p in OUT.glob("*.pth")))