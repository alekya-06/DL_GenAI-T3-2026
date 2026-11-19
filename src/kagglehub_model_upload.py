import os
import kagglehub
from scipy.special import softmax

# Point directly to the checkpoints folder containing best_unet.pth
model_dir = "notebooks/checkpoints_segformer/softmax-2.5x"

print(f"Uploading files from: {os.path.abspath(model_dir)}")
print(f"Files inside: {os.listdir(model_dir)}")

handle = "alekyaduvvuri/segformer_softmax_2.5x/pytorch/2.0"

kagglehub.model_upload(
    handle=handle,
    local_model_dir=model_dir,
    version_notes="Best Segformer model checkpoint"
)

