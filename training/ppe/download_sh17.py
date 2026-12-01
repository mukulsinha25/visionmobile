"""Download the SH17 PPE dataset (Roboflow COCO export mirrored on Hugging Face).
Dataset: SH17 (Ahmad & Rahimi 2024), original license CC BY-NC-SA 4.0 (non-commercial, share-alike).
Images are pre-stretched to 640x640 by the mirror.
"""
from huggingface_hub import snapshot_download
snapshot_download(repo_id="fathansanum/SH-17-Dataset", repo_type="dataset", local_dir="data/sh17_raw", max_workers=8)
print("done")
