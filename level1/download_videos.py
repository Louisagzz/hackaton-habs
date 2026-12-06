"""Acquire and verify pinned HABS MP4s using the caller's authorized Hub access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

from huggingface_hub import HfApi, hf_hub_download

REVISION = '3fea05994e17494a4da6b1d50ad7b7e8d4cdb096'
REPO = 'HABSteam/multimodal-eeg-emotion'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    pinned = json.loads(a.inventory.read_text())
    if (pinned['repo_id'], pinned['revision']) != (REPO, REVISION):
        raise SystemExit('Inventory does not match the reviewed release')
    local = {x['path']: x['size'] for x in pinned['files']
             if x['path'].startswith('videos/') and x['path'].endswith('.mp4')}
    tree = list(HfApi().list_repo_tree(REPO, path_in_repo='videos', recursive=True,
                                     revision=REVISION, repo_type='dataset', token=True))
    remote = {f.path: f for f in tree if hasattr(f, 'size') and f.path.endswith('.mp4')}
    if {p: f.size for p, f in remote.items()} != local or len(remote) != 256:
        raise SystemExit('Remote media inventory differs from the original pin')
    if not all(f.lfs and re.fullmatch('[a-f0-9]{64}', f.lfs.sha256) for f in remote.values()):
        raise SystemExit('Missing pinned LFS digest')
    a.out.mkdir(mode=0o700, parents=True, exist_ok=True)

    def transfer(item):
        for retry in range(3):
            try:
                path = Path(hf_hub_download(REPO, item.path, repo_type='dataset', revision=REVISION,
                                            local_dir=a.out, token=True, etag_timeout=20))
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                return path.stat().st_size == item.size and digest == item.lfs.sha256
            except Exception:
                if retry == 2:
                    return False
                time.sleep(2**retry)
        return False

    count = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, status in enumerate(pool.map(transfer, remote.values()), 1):
            count += status
            if i % 16 == 0:
                print(f'Media verified: {count}/{i} completed, {len(remote)} expected', flush=True)
    (a.out / 'integrity.json').write_text(json.dumps({'revision': REVISION, 'assets': len(remote),
        'verified': count, 'bytes': sum(local.values())}, indent=2))
    if count != len(local):
        raise SystemExit('Some media did not pass the inventory/digest check')


if __name__ == '__main__':
    main()
