"""Download the LLM-judge model (public, ungated) for the Task-3c spot check. No tokens used/copied."""
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT = Path(__file__).resolve().parents[1] / "models"  # code/models
repo = "Qwen/Qwen3-32B"
dest = ROOT / repo.split("/")[-1]
if dest.exists() and len(list(dest.glob("*.safetensors"))) >= 17:
    print("SKIP already present", repo, flush=True)
else:
    print("DOWNLOAD start", repo, "->", dest, flush=True)
    snapshot_download(repo_id=repo, local_dir=str(dest), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.json", "LICENSE"])
    print("DOWNLOAD done", repo, flush=True)
print("JUDGE_DOWNLOAD_DONE", flush=True)
