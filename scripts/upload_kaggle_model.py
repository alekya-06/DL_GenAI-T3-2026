"""Upload a training run folder (best.pth, epoch_*.pth, config.yaml, history.csv) to Kaggle Models.

    python scripts/upload_kaggle_model.py --run-dir checkpoints/segformer_b2_x2_pairdice \
        --handle <kaggle-user>/segformer-b2-x2-pairdice/pytorch/v1 --notes "CE + per-pair Dice"

Needs KAGGLE_USERNAME / KAGGLE_KEY (env vars or Kaggle secrets).
Upload .pth files as they are: zipping them first is what produced the unzipped
`data.pkl` folders that later had to be rebuilt.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--handle", required=True, help="owner/model/framework/variation")
    ap.add_argument("--notes", default="")
    ap.add_argument("--include-epochs", action="store_true", help="also upload epoch_*.pth")
    args = ap.parse_args()

    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        os.environ.setdefault("KAGGLE_USERNAME", secrets.get_secret("KAGGLE_USERNAME"))
        os.environ.setdefault("KAGGLE_KEY", secrets.get_secret("KAGGLE_KEY"))
    except Exception:
        pass
    import kagglehub

    run_dir = Path(args.run_dir)
    patterns = ["best.pth", "config.yaml", "history.csv", "final_metrics.json"]
    if args.include_epochs:
        patterns.append("epoch_*.pth")
    with tempfile.TemporaryDirectory() as tmp:
        for pat in patterns:
            for p in run_dir.glob(pat):
                shutil.copy(p, Path(tmp) / p.name)
        print("uploading:", sorted(os.listdir(tmp)))
        kagglehub.model_upload(handle=args.handle, local_model_dir=tmp, version_notes=args.notes)
    print("done:", args.handle)


if __name__ == "__main__":
    main()
