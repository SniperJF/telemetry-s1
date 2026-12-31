"""Download public HF weights into the local models/ directory. No tokens used."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "models"  # code/models
ROOT.mkdir(parents=True, exist_ok=True)
MODELS = [
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen2.5-32B-Instruct",
    "amazon/chronos-bolt-small",
]
for repo in MODELS:
    dest = ROOT / repo.split("/")[-1]
    has = dest.exists() and any(dest.rglob("*.safetensors"))
    if has:
        print("SKIP already present", repo, flush=True)
        continue
    print("DOWNLOAD start", repo, "->", dest, flush=True)
    snapshot_download(repo_id=repo, local_dir=str(dest))
    print("DOWNLOAD done", repo, flush=True)
print("ALL_DOWNLOADS_DONE", flush=True)
