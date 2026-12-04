"""Preflight a paired-session corpus or extract local recordings with the Phase 3 extractor."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from threading import Lock
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

import pandas as pd
from huggingface_hub import hf_hub_download
from threadpoolctl import threadpool_limits

from crossday_design import ROOT, PRIVATE, load_annotations, save_private

sys.path.insert(0, str(ROOT / 'scripts/features'))
from expansion import extract_session
from download_pilot import inventory, acquire

SPLITS = ROOT / 'reports/eda/splits_internal/participant.csv'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def plan(manifest, source, labels, splits, include_incomplete=False):
    files = inventory(manifest, source)
    status = {r['path']: r['status'] for r in files}
    if any(s == 'size_mismatch' for s in status.values()):
        raise ValueError('Allowlisted files with incorrect sizes need review')
    full_scale = manifest.get('full_scale', False)
    if full_scale:
        from crossday_full_design import frozen_covariates, sha256
        if manifest.get('frozen_split_sha256') != sha256(splits):
            raise ValueError('Full manifest does not match the frozen participant split')
        rows = frozen_covariates(labels, splits)
        roles = rows.dropna(subset=['participant_split']).set_index('participant_id').participant_split.to_dict()
    else:
        rows, ids = load_annotations(labels, splits, 'split')
        roles = dict.fromkeys(ids, 'train')
    known = set(rows[['participant_id', 'day', 'cohort']].itertuples(index=False, name=None))
    selections = {(r['participant_id'], r['day']): r for r in manifest['participants']}
    if len(selections) != len(manifest['participants']):
        raise ValueError('Duplicate manifest session')
    cached, pending, visited, all_paths = [], [], set(), set()
    complete_pairs = 0
    for pair in manifest['pairs']:
        pid, days = pair['participant_id'], pair['days']
        role = pair.get('split', 'train')
        permitted_lengths = (2, 3) if full_scale else (2,)
        if (roles.get(pid) != role or len(days) not in permitted_lengths or
                days != sorted(set(days))):
            raise ValueError('Pair outside its frozen participant partition or nonchronological')
        current, complete = [], True
        for day in days:
            key = (pid, day)
            selected = selections[key]
            if (key in visited or (pid, day, selected['cohort']) not in known or
                    selected.get('split', 'train') != role):
                raise ValueError('Session repeated or absent from frozen annotations')
            visited.add(key)
            path = selected['metadata_path']
            if status[path] != 'present_size_ok':
                raise ValueError('Pinned session metadata missing from local corpus')
            doc = json.loads((source / path).read_text())['dataset_export']
            if (doc['source'], doc['participant_id'], doc['day']) != ('PREPROCESSED', pid, f'day{day}'):
                raise ValueError('Metadata source or session identity differs from manifest')
            names = [path]
            for task in ('emotion-video', 'resting-state'):
                segment = doc['segments'][task]
                names.extend(str(Path(path).parent / segment[k]) for k in ('file', 'record_map'))
            all_paths.update(names)
            complete &= all(status[n] == 'present_size_ok' for n in names)
            current.append((selected, names))
        complete_pairs += complete
        (cached if complete else pending).extend(current)
    if visited != set(selections) or all_paths != set(status):
        raise ValueError('Manifest includes unpaired sessions or unreferenced files')
    missing = [f for f in files if f['status'] == 'absent']
    return cached + pending if include_incomplete else cached, dict(total_pairs=len(manifest['pairs']), complete_cached_pairs=complete_pairs,
                        missing_files=len(missing), missing_bytes=sum(f['size'] for f in missing))


def extract_cached(source, selection, names, manifest, ends, cache, code_sha, temporal_eeg=True):
    stat_keys = [(n, (source / n).stat().st_size, (source / n).stat().st_mtime_ns) for n in names]
    expected = {r['path']: r['sha256'] for r in manifest['files']
                if r['path'] in names and 'sha256' in r}
    cache_key = digest([str(source), manifest['revision'], selection, stat_keys, code_sha,
                        ends, temporal_eeg, expected])
    folder = cache / cache_key
    if (folder / 'complete.json').is_file():
        return folder / 'events.csv'
    if manifest.get('full_scale'):
        from crossday_full_design import sha256
        for name in names:
            if name.endswith('.bdf') and sha256(source / name) != expected.get(name):
                raise ValueError('Waveform SHA-256 does not match pinned Hub content')
    temporary = Path(tempfile.mkdtemp(dir=cache))
    try:
        with threadpool_limits(limits=1):
            events, quality = extract_session(source, selection, manifest, ends, temporal_eeg=temporal_eeg)
        if events.empty or not events.event_uid.is_unique:
            raise ValueError('Empty or nonunique event extraction')
        events.to_csv(temporary / 'events.csv', index=False)
        pd.DataFrame(quality).to_csv(temporary / 'quality.csv', index=False)
        save_private(temporary / 'complete.json', {'revision': manifest['revision'], 'key': cache_key,
                     'events': len(events), 'window_valid': int(events.window_valid.sum()),
                     'timing_reasons': dict(Counter(events.timing_reason))})
        try:
            temporary.rename(folder)
        except OSError:
            if not (folder / 'complete.json').is_file():
                raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return folder / 'events.csv'


def run(args):
    source = args.data.resolve()
    output = args.out.resolve()
    if output.is_relative_to(source):
        raise ValueError('Feature outputs must be outside the recording tree')
    manifest = json.loads(args.manifest.read_text())
    available, stats = plan(manifest, source, args.labels, args.splits, args.acquire)
    print(json.dumps(stats))
    if args.check:
        return stats
    if not available or (stats['missing_files'] and not (args.cached_pairs_only or args.acquire)):
        raise ValueError('Exact corpus is unavailable. Use --check to inspect local coverage')
    sizes = {item['path']: item['size'] for item in manifest['files']}
    if args.acquire:
        approved = json.loads(args.missing_manifest.read_text())
        allowed_bdfs = {r['path']: r['size'] for r in approved['files']}
        if manifest.get('full_scale'):
            expected = {r['path']: r.get('sha256') for r in manifest['files']}
            if any(not r.get('sha256') or r['sha256'] != expected.get(r['path']) for r in approved['files']):
                raise ValueError('Acquisition digests differ from the full pinned corpus')
        absent = {r['path'] for r in inventory(manifest, source) if r['status'] == 'absent'}
        if not absent <= set(allowed_bdfs) or any(not p.endswith('.bdf') or sizes.get(p) != size
                                                  for p, size in allowed_bdfs.items()):
            raise ValueError('Missing-file manifest differs from the paired BDF allowlist')
    lookup = pd.read_csv(args.labels.parent / 'markers.csv')
    if not lookup['Start Marker'].is_unique:
        raise ValueError('Ambiguous marker lookup')
    ends = lookup.set_index('Start Marker')['End Marker'].to_dict()
    cache = output / 'session_cache'
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    code = [ROOT / 'scripts/features' / fname for fname in ('expansion.py', 'pilot.py', 'signals.py')]
    code_sha = [hashlib.sha256(p.read_bytes()).hexdigest() for p in code]
    started = perf_counter()
    futures = {}
    downloaded = 0
    state_lock = Lock()
    last_print = -5.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context('spawn')) as executor:
        def record_progress():
            nonlocal last_print
            elapsed = perf_counter() - started
            done = sum(job.done() and job.exception() is None for job in futures.values())
            rate = downloaded / elapsed if downloaded else None
            remaining_bytes = max(0, stats['missing_bytes'] - downloaded)
            pending = len(available) - done
            extraction_rate = done / elapsed if done else None
            estimates = [remaining_bytes / rate if rate else None,
                         pending / extraction_rate if extraction_rate else None]
            save_private(output / 'progress_internal.json', dict(
                elapsed_seconds=elapsed, finished_sessions=done, remaining_sessions=pending,
                sessions_per_second=extraction_rate, downloaded_bytes=downloaded,
                observed_download_bytes_per_second=rate, remaining_bytes=remaining_bytes,
                estimated_remaining_seconds=max(estimates) if all(e is not None for e in estimates)
                else (estimates[1] if remaining_bytes == 0 else None)))
            if elapsed - last_print >= 5 or pending == 0:
                last_print = elapsed
                from_disk = [r for r in inventory(manifest, source) if r['path'].endswith('.bdf')]
                left = sum(r['status'] != 'present_size_ok' for r in from_disk)
                total = sum(r['size'] for r in from_disk)
                complete = sum(r['size'] for r in from_disk if r['status'] == 'present_size_ok')
                eta = f'{remaining_bytes/rate/60:.1f} min' if rate else 'pending'
                received = f'{rate/1e6:.1f} MB/s' if rate else '0 MB/s'
                print(f'{complete/1e9:.2f}/{total/1e9:.2f} GB ({complete/total:.1%}) | '
                      f'{left} files left | {received} | transfer ETA {eta} | '
                      f'{done}/{len(available)} sessions extracted', flush=True)

        def schedule_ready():
            for selection, names in available:
                key = (selection['participant_id'], selection['day'])
                if key in futures:
                    continue
                if all((source / n).is_file() and (source / n).stat().st_size == sizes[n] for n in names):
                    futures[key] = executor.submit(extract_cached, source, selection, names,
                                                   manifest, ends, cache, code_sha)
            record_progress()

        def fetch(repo_id, *, filename, **kwargs):
            nonlocal downloaded
            # acquire() has already verified the exact digest, quota and permission.
            with state_lock:
                schedule_ready()
            path = hf_hub_download(repo_id, filename=filename, token=True, **kwargs)
            if Path(path).stat().st_size != sizes[filename]:
                raise ValueError('Downloaded BDF size differs from pinned inventory')
            with state_lock:
                downloaded += sizes[filename]
                schedule_ready()
            return path

        if args.acquire:
            acquire(args.missing_manifest, source, enabled=True, authorization=args.authorization, fetch=fetch,
                    workers=args.download_workers)
        schedule_ready()
        if len(futures) != len(available):
            raise ValueError('Paired files disappeared during preflight or acquisition')
        for future in as_completed(futures.values()):
            future.result()
            record_progress()
        paths = [future.result() for future in futures.values()]
    frames = [pd.read_csv(path, low_memory=False) for path in paths]
    result = pd.concat(frames, ignore_index=True)
    if not result.event_uid.is_unique:
        raise ValueError('Duplicate event identity in combined corpus')
    with tempfile.NamedTemporaryFile(dir=output, suffix='.csv', delete=False) as file:
        temporary = Path(file.name)
    try:
        result.to_csv(temporary, index=False)
        temporary.replace(output / 'event_features_internal.csv')
    finally:
        temporary.unlink(missing_ok=True)
    save_private(output / 'extraction_internal.json', dict(stats, code_sha256=code_sha,
                 manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), temporal_eeg=True,
                 events=int(len(result)), valid_windows=int(result.window_valid.sum()),
                 timing_reasons=dict(Counter(result.timing_reason)), session_cache=[p.parent.name for p in paths]))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=PRIVATE / 'waveform_manifest_internal.json')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/labels_train.csv')
    parser.add_argument('--splits', type=Path, default=SPLITS)
    parser.add_argument('--out', type=Path, default=PRIVATE / 'extraction')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--cached-pairs-only', action='store_true')
    parser.add_argument('--acquire', action='store_true')
    parser.add_argument('--download-workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--missing-manifest', type=Path, default=PRIVATE / 'missing_bdfs_internal.json')
    parser.add_argument('--authorization', type=Path)
    args = parser.parse_args()
    if args.acquire and (args.authorization is None or args.cached_pairs_only or args.check):
        parser.error('--acquire requires --authorization and a full execution')
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
