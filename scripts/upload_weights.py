import os
from huggingface_hub import HfApi

REPO = "alya06/defect-segformer-b2"   
FILES = [
    "weights/best_segformer_softmax_mit-b2_kaggle_cos20_x2_pairdice.pth",
    "weights/best_segformer_softmax_mit-b2_kaggle_cos20_x2_pairdice_stronger_aug.pth",
]

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(REPO, repo_type="model", exist_ok=True)   
for f in FILES:
    api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f),
                    repo_id=REPO, repo_type="model")
    print("uploaded", f)