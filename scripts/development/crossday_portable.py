"""Run the HABS V1 research pipeline on a local corpus or verify its sample coverage."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyedflib

from crossday_design import save_private
from crossday_extract import run as extract


def contained(root, path):
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f'Input path escapes data_dir: {path}')
    return candidate


def rest_session_checks(data, limit=None):
    """Read the fixed pre-video rest window and retain only quality counts."""
    from pilot import REST_WINDOW, audit_header, extract_window

    sessions = sorted((data / 'PREPROCESSED').glob('*/*_metadata.json'))
    if not sessions:
        raise ValueError('No PREPROCESSED sample metadata found')
    summary = []
    for meta_path in sessions[:limit]:
        if not meta_path.resolve().is_relative_to(data):
            raise ValueError('Sample metadata escapes data_dir')
        meta = json.loads(meta_path.read_text())
        export = meta['dataset_export']
        if export['source'] != 'PREPROCESSED':
            raise ValueError('Unexpected sample metadata source')
        rest = export['segments']['resting-state']
        emotion = export['segments'].get('emotion-video')
        if emotion and rest['metadata_time_origin_s'] + rest['duration_s'] > emotion['metadata_time_origin_s']:
            raise ValueError('Sample rest is not before the emotion-video recording')
        root = meta_path.parent.resolve()
        if not root.is_relative_to(data):
            raise ValueError('Sample session escapes data_dir')
        path = contained(root, rest['file'])
        mapping = json.loads(contained(root, rest['record_map']).read_text())
        if int(mapping['TotalSamples']) != int(rest['n_samples']):
            raise ValueError('Rest sample count differs between metadata and record map')
        quality, temporal = [], {}
        with pyedflib.EdfReader(str(path)) as reader:
            _, channels = audit_header(reader, path, mapping, rest, {'task': 'resting-state'})
            features, available, reasons, eeg_n = extract_window(
                reader, channels, *REST_WINDOW, quality, {'context': 'rest_baseline_5_25s'},
                temporal_eeg=temporal,
            )
        if not features or not all(np.isfinite(list(features.values()))):
            raise ValueError('Sample produced no finite rest feature vector')
        summary.append(dict(
            scalar_features=len(features), eeg_channels=eeg_n, modalities=available,
            temporal_values=sum(len(frames) for bands in temporal.values() for frames in bands.values()),
            quality_windows=len(quality), quality_flags=reasons,
            emotion_video_bdf_present=bool(emotion and contained(root, emotion['file']).is_file()),
        ))
    return summary


def sample_features(data, out):
    from pilot import REST_WINDOW

    summary = rest_session_checks(data)
    result = dict(mode='rest_extraction', rest_window_s=list(REST_WINDOW), sessions=summary,
                  trial_extraction_and_scoring_require='paired emotion-video BDFs, labels, and a frozen manifest')
    save_private(out / 'sample_verification.json', result)
    print(json.dumps(result))


def development_manifest(data, source, dest):
    frozen = json.loads(source.read_text())
    if not frozen.get('full_scale'):
        raise ValueError('Expected a full-scale frozen HABS manifest')
    roles = {'train', 'validation'}
    pairs = [p for p in frozen['pairs'] if p['split'] in roles]
    sessions = [s for s in frozen['participants'] if s['split'] in roles]
    if {p['split'] for p in pairs} != roles:
        raise ValueError('A frozen train and validation partition is required')
    paths = set()
    for session in sessions:
        rel = Path(session['metadata_path'])
        metadata = json.loads(contained(data, rel).read_text())['dataset_export']
        paths.add(str(rel))
        for task in ('resting-state', 'emotion-video'):
            segment = metadata['segments'][task]
            paths.update(str(rel.parent / segment[key]) for key in ('file', 'record_map'))
    files = [f for f in frozen['files'] if f['path'] in paths]
    if len(files) != len(paths) or {f['path'] for f in files} != paths:
        raise ValueError('Development inputs differ from the frozen file inventory')
    # Keep only fields consumed by the extractors and scorer to avoid copying
    # aggregate inventory or participant lists belonging to the test partition.
    scoped = {key: frozen[key] for key in ('repo_id', 'full_scale', 'revision', 'frozen_split_sha256')}
    scoped.update(files=files, pairs=pairs, participants=sessions,
                  total_bytes=sum(item['size'] for item in files))
    if dest.exists() and json.loads(dest.read_text()) != scoped:
        raise ValueError('Output directory is bound to a different development manifest')
    if not dest.exists():
        save_private(dest, scoped)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--sample', action='store_true')
    modes.add_argument('--check', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--splits', type=Path)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    data, out = args.data_dir.resolve(), args.out_dir.resolve()
    if not data.is_dir() or out.is_relative_to(data) or data.is_relative_to(out):
        parser.error('Use an existing data_dir and a separate out_dir')
    if not args.sample and (not args.manifest or not args.splits or (not args.check and not args.ledger)):
        parser.error('Use --manifest and --splits, and provide --ledger for scoring')
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    if args.sample:
        sample_features(data, out)
        return
    from crossday_full_design import frozen_covariates
    import crossday_full_linear as linear

    manifest = development_manifest(data, args.manifest, out / 'development_manifest_internal.json')
    labels = data / 'labels_train.csv'
    extracted = out / 'extraction'
    extract(argparse.Namespace(data=data, out=extracted, labels=labels, splits=args.splits,
                              manifest=manifest, acquire=False, check=args.check,
                              cached_pairs_only=False, workers=args.workers))
    if args.check:
        return
    linear.LABELS = labels
    linear.SPLITS = args.splits
    linear.LEDGER = args.ledger
    linear.frozen_covariates = partial(frozen_covariates, labels, args.splits)
    sys.argv = [sys.argv[0], '--events', str(extracted / 'event_features_internal.csv'),
                '--manifest', str(manifest), '--out', str(out / 'linear')]
    linear.main()


if __name__ == '__main__':
    main()
