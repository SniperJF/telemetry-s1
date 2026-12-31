"""Download the two public base models at PINNED revisions (no token needed)."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "models"
PINNED = {
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",  # Apache-2.0
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",  # Qwen Research License
}
for repo, rev in PINNED.items():
    dest = ROOT / repo.split("/")[1]
    snapshot_download(repo_id=repo, revision=rev, local_dir=str(dest))
    (dest / "PINNED_REVISION.txt").write_text(f"{repo}@{rev}\n")
    print("ok", repo, rev, flush=True)
