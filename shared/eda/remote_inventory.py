"""Read pinned remote file metadata only; downloads no dataset payloads."""
import json
from pathlib import Path

from huggingface_hub import HfApi

REVISION = "3fea05994e17494a4da6b1d50ad7b7e8d4cdb096"
REPO = "HABSteam/multimodal-eeg-emotion"


def main():
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError("Unexpected remote revision")
    files = [{"path": item.rfilename, "size": item.size} for item in info.siblings]
    if any(item["size"] is None for item in files):
        raise ValueError("Remote file sizes unavailable")
    target = Path(__file__).resolve().parents[2] / "data/remote_files.json"
    target.write_text(json.dumps({"repo_id": REPO, "revision": info.sha, "files": files}, indent=2) + "\n")
    print(f"Pinned file inventory: {len(files)} entries; no recordings downloaded")


if __name__ == "__main__":
    main()
