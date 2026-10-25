import os
import kagglehub

# Point directly to the checkpoints folder containing best_unet.pth
model_dir = "notebooks/checkpoints_segformer"

print(f"Uploading files from: {os.path.abspath(model_dir)}")
print(f"Files inside: {os.listdir(model_dir)}")

handle = "alekyaduvvuri/segformer_softmax/pytorch/1.0"

kagglehub.model_upload(
    handle=handle,
    local_model_dir=model_dir,
    version_notes="Best U-Net model checkpoint"
)