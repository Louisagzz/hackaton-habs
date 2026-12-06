"""Pinned acquisition: dry-run by default, skip valid files, require storage authorization."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download
from remote_inventory import REVISION, REPO


def validate_manifest(manifest):
    if manifest['revision'] != REVISION or manifest['repo_id'] != REPO:
        raise ValueError('Only the reviewed pinned HABS revision is allowed')
    files=manifest['files'];names=[x['path'] for x in files]
    if not names or len(set(names))!=len(names):raise ValueError('Allowlist must be nonempty and unique')
    for item in files:
        name=item['path'];path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name or not path.parts or path.parts[0]!='PREPROCESSED' or str(path)!=name:
            raise ValueError('Unsafe path')
        if path.suffix not in ('.bdf','.record_map','.json'):raise ValueError('Unexpected file type')
        if type(item['size']) is not int or item['size']<0:raise ValueError('Missing file size')
    total=sum(x['size'] for x in files)
    if total!=manifest['total_bytes']:raise ValueError('Allowlist total does not match')
    return total


def safe_target(data,name):
    root=Path(data).resolve();path=(root/name).resolve()
    if not path.is_relative_to(root):raise ValueError('Input path escapes dataset root')
    return path


def inventory(manifest,data):
    validate_manifest(manifest)
    rows=[]
    for item in manifest['files']:
        path=safe_target(data,item['path'])
        status='absent' if not path.exists() else 'present_size_ok' if path.is_file() and path.stat().st_size==item['size'] else 'size_mismatch'
        rows.append({**item,'status':status})
    return rows


def acquire(manifest_path,data,enabled=False,authorization=None,fetch=hf_hub_download,workers=1):
    manifest_path=Path(manifest_path);manifest=json.loads(manifest_path.read_text())
    rows=inventory(manifest,data)
    if any(r['status']=='size_mismatch' for r in rows):raise ValueError('Existing file size mismatch; preserve it for review')
    missing=[r for r in rows if r['status']=='absent']
    if enabled:
        if authorization is None:raise ValueError('Institutional storage authorization and verified quota required')
        approved=json.loads(Path(authorization).read_text())
        checks=(approved.get('institutional_storage_authorized') is True,
                approved.get('quota_verified') is True,approved.get('revision')==REVISION,
                approved.get('manifest_sha256')==hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                type(approved.get('approved_bytes')) is int and approved['approved_bytes']>=sum(r['size'] for r in missing))
        if not all(checks):raise ValueError('Invalid or insufficient storage/quota authorization')
        def download(item):
            # Recheck at the point of use; resume skips valid files even without Hub cache metadata.
            path=safe_target(data,item['path'])
            if path.exists():
                if path.is_file() and path.stat().st_size==item['size']:return
                raise ValueError('File changed after preflight')
            downloaded=Path(fetch(REPO,repo_type='dataset',filename=item['path'],revision=REVISION,local_dir=Path(data)))
            if downloaded.resolve()!=path or not path.is_file() or path.stat().st_size!=item['size']:
                raise ValueError('Downloaded path or size mismatch')
        if workers == 1:
            for item in missing:
                download(item)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(download, missing):
                    pass
    return {'enabled':enabled,'valid_cached_files':sum(r['status']=='present_size_ok' for r in rows),
            'missing_files':len(missing),'missing_bytes':sum(r['size'] for r in missing),'files':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2]/'data')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    result=acquire(args.manifest,args.data,args.download,args.authorization)
    print(f"{'DOWNLOAD' if args.download else 'DRY RUN'}: {result['valid_cached_files']} valid cached; {result['missing_files']} missing; {result['missing_bytes']:,} bytes")


if __name__=='__main__':main()
