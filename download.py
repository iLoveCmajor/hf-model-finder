import filecmp
import logging
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# The exact revision the corpus embeddings and evaluation numbers were built
# with, so a fresh download can't silently switch to a newer model.
EMBEDDER_REPO = "Xenova/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"

ONNX_CANDIDATES = [
    "onnx/model.onnx",
    "onnx/encoder_model.onnx",
    "model.onnx",
]

def download(repo, revision, dest="models"):
    dest = Path(dest) / repo
    dest.mkdir(parents=True, exist_ok=True)

    files = list_repo_files(repo_id=repo, revision=revision)
    onnx_file = next((c for c in ONNX_CANDIDATES if c in files), None)
    if not onnx_file:
        raise FileNotFoundError(f"No ONNX model found in {repo}")

    artifacts = [("tokenizer.json", "tokenizer.json"), (onnx_file, "model.onnx")]
    onnx_ext = onnx_file + "_data"
    if onnx_ext in files:
        artifacts.append((onnx_ext, "model.onnx_data"))

    for remote, local in artifacts:
        src = hf_hub_download(repo_id=repo, filename=remote, revision=revision)
        dst = dest / local
        if dst.exists() and filecmp.cmp(src, dst, shallow=False):
            print(f"  verified {dst}")
        else:
            staged = dst.with_suffix(dst.suffix + ".download")
            shutil.copy2(src, staged)
            staged.replace(dst)
            print(f"  saved {dst}")


if __name__ == "__main__":
    download(EMBEDDER_REPO, EMBEDDER_REVISION)
