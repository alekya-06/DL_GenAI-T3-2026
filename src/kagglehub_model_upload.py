import os
import kagglehub

# Point directly to the checkpoints folder containing best_unet.pth
model_dir = "/Users/rkduvvur/personal/DL_GenAI-T3-2026/notebooks/checkpoints_segformer/softmax_mit-b2_cos20"

print(f"Uploading files from: {os.path.abspath(model_dir)}")
print(f"Files inside: {os.listdir(model_dir)}")

handle = "alekyaduvvuri/segformer_softmax_mit-b2/pytorch/2.0"

kagglehub.model_upload(
    handle=handle,
    local_model_dir=model_dir,
    version_notes="Best Segformer model checkpoint"
)