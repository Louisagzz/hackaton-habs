"""Build development-only EEG tensors using the frozen V1 timing and panel definitions."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import gcd
import json
from pathlib import Path
import os
from time import perf_counter

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, resample_poly, sosfiltfilt, periodogram

from crossday_full_design import MANIFEST, LABELS, SPLITS, sha256
from crossday_full_linear import panels, rating_values, allowed_labels, workload
from crossday_linear import source_residuals, STIM
from habs_crossday_baseline import stimulus_predictions
from crossday_portable import development_manifest
from pilot import audit_header, mapped_channels
from signals import BANDS, sample_window

PRIVATE = MANIFEST.parent
FS = 128
SECONDS = 8


def alignment(folder):
    """Keep only frozen development sessions, preserving original rating row IDs."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    scope = development_manifest(LABELS.parent, MANIFEST, folder / 'manifest.json')
    manifest = json.loads(scope.read_text())
    participants = {r['participant_id'] for r in manifest['participants']}
    assignments = pd.read_csv(SPLITS, usecols=['participant_id', 'split'])
    reserved = set(assignments.loc[assignments.split.eq('test'), 'participant_id'])
    if len(reserved) != 74 or reserved & participants or len(participants) != 108:
        raise ValueError('Frozen participant coverage mismatch')
    events = folder / 'events.csv'
    if not events.is_file():
        temporary = events.with_suffix('.tmp')
        with temporary.open('w') as out:
            for i, chunk in enumerate(pd.read_csv(PRIVATE / 'full_extraction/event_features_internal.csv',
                                                   chunksize=512, low_memory=False)):
                chunk.loc[chunk.participant_id.isin(participants)].to_csv(out, header=i == 0, index=False)
        temporary.replace(events)
    (folder / 'extraction_internal.json').write_text(json.dumps(dict(manifest_sha256=sha256(scope))))
    manifest, rows = workload(events, scope)
    rows = rows.sort_index().copy()
    tasks = panels(manifest, rows, 'validation')
    source = rows.loc[rows.participant_split.eq('train')].copy()
    labels = rating_values(set(source.index) | allowed_labels(tasks, same_day=True))
    source['rating_arousal'] = labels.loc[source.index]
    residual = source_residuals(source)
    stimulus, mean = stimulus_predictions(source, rows[STIM])
    rows['target'] = labels.reindex(rows.index)
    rows['residual'] = residual.reindex(rows.index)
    rows['stimulus'] = stimulus
    rows['global_mean'] = mean
    rows['slot'] = np.arange(len(rows))
    encoded = [dict(name=t.name, budget=t.budget, pid=t.pid, calibration=t.calibration,
                    query=t.query.index.tolist()) for t in tasks]
    (folder / 'panels.json').write_text(json.dumps(encoded))
    columns = ['participant_id', 'day', 'slot', 'participant_split', 'target', 'residual', 'stimulus',
               'global_mean', 'source_bdf', 'source_metadata', 'source_record_map',
               'window_relative_start_s', 'window_relative_end_s']
    rows[columns].to_csv(folder / 'rows.csv', index_label='row_id')
    return manifest, rows


def files_for(selection):
    data = LABELS.parent
    meta = data / selection['metadata_path']
    segment = json.loads(meta.read_text())['dataset_export']['segments']['emotion-video']
    return meta.parent / segment['file'], meta.parent / segment['record_map'], segment


def bdf_samples(path, reader):
    # Continuous BDF records store little-endian signed 24-bit samples without
    # interleaving channels within each record. Use the audited EDF signal indices.
    with path.open('rb') as stream:
        header = stream.read(256)
        header_bytes = int(header[184:192])
        records = int(header[236:244])
        duration = float(header[244:252])
        signals = int(header[252:256])
        fields = stream.read(256 * signals)
    counts = np.array([int(fields[j:j+8]) for j in range(216*signals, 224*signals, 8)])
    if (not header[192:236].startswith(b'BDF+C') or duration != 1 or
            records != reader.datarecords_in_file or header_bytes != 256 * (signals+1) or
            header_bytes + 3*counts.sum()*records != path.stat().st_size or
            not np.array_equal(counts[:reader.signals_in_file], reader.getNSamples()//records)):
        raise ValueError('BDF record layout failed independent file/header cross-check')
    offsets = np.r_[0, np.cumsum(counts[:-1])] * 3
    data = np.memmap(path, mode='r', offset=header_bytes, dtype=np.uint8,
                     shape=(records, int(3*counts.sum())))
    return data, offsets, counts


def digital_window(data, offsets, counts, channel, samples):
    records, in_record = np.divmod(samples, counts[channel])
    position = offsets[channel] + 3*in_record
    low = data[records, position].astype(np.int32)
    middle = data[records, position+1].astype(np.int32)
    high = data[records, position+2].view(np.int8).astype(np.int32)
    return low | (middle << 8) | (high << 16)


def extract_recording(folder, job, channels):
    selection, windows = job
    if not windows:
        return 0, 0, 0, []
    started = perf_counter()
    path, map_path, segment = files_for(selection)
    mapping = json.loads(map_path.read_text())
    raw = np.lib.format.open_memmap(folder / 'wave.npy', mode='r+')
    compact = np.lib.format.open_memmap(folder / 'spectral.npy', mode='r+')
    available = np.lib.format.open_memmap(folder / 'available.npy', mode='r+')
    slots = np.array([r[0] for r in windows])
    kept = 0
    rates = set()
    with pyedflib.EdfReader(str(path)) as reader:
        _, mapped = audit_header(reader, path, mapping, segment, {})
        selected = [c for c in mapped if c['modality'] == 'EEG' and c['header_ok'] and c['map_unit'] == 'uV']
        if len({c['name'] for c in selected}) != len(selected):
            raise ValueError('Duplicate EEG channel name')
        bdf, offsets, counts = bdf_samples(path, reader)
        for pos, c in enumerate(selected):
            i, name, fs = c['index'], c['name'], c['fs']
            if not 900 <= fs <= 1100 or fs != counts[i]:
                raise ValueError(f'Unexpected native EEG rate {fs}')
            rates.add(int(fs))
            starts, stops = np.array([sample_window(a, b, fs, [c['valid']]) for _, a, b in windows]).T
            if not np.all(stops - starts == int(fs) * SECONDS):
                raise ValueError('Nonuniform frozen EEG window length')
            samples = starts[:, None] + np.arange(int(fs)*SECONDS)
            digital = digital_window(bdf, offsets, counts, i, samples)
            if pos in (0, len(selected)-1):
                expected = reader.readSignal(i, int(starts[0]), 32, digital=True)
                if not np.array_equal(digital[0, :32], expected):
                    raise ValueError('Direct BDF read differs from pyEDFlib')
            low, high = reader.getDigitalMinimum(i), reader.getDigitalMaximum(i)
            ok = (((digital <= low) | (digital >= high)).mean(axis=1) <= .01)
            ok &= (np.diff(digital, axis=1) == 0).mean(axis=1) < .99
            ok &= digital.std(axis=1) > 0
            if not ok.any():
                continue
            scale = (reader.getPhysicalMaximum(i) - reader.getPhysicalMinimum(i))/(high-low)
            x = digital[ok].astype(np.float32) * scale
            x -= x.mean(axis=-1, keepdims=True)
            divisor = gcd(FS, int(fs))
            x = resample_poly(x, FS//divisor, int(fs)//divisor, axis=-1, padtype='line').astype(np.float32)
            j = channels[name]
            raw[slots[ok], j] = x
            frequencies, density = periodogram(x.reshape(-1, SECONDS, FS), fs=FS, axis=-1, window='hann')
            log_power, entropy = [], []
            for lo, hi in BANDS.values():
                power = density[..., (frequencies >= lo) & (frequencies < hi)].sum(axis=-1)
                filtered = sosfiltfilt(butter(3, [lo, hi], btype='bandpass', fs=FS, output='sos'), x, axis=-1)
                var = filtered.reshape(-1, SECONDS, FS).var(axis=-1)
                log_power.append(np.log(np.maximum(power, 1e-8)))
                entropy.append(.5*np.log(2*np.pi*np.e*np.maximum(var, 1e-8)))
            compact[slots[ok], j] = np.concatenate([np.stack(entropy, axis=-1), np.stack(log_power, axis=-1)], axis=-1).reshape(-1, 80)
            available[slots[ok], j] = True
            kept += int(ok.sum())
    return len(slots), kept, perf_counter() - started, sorted(rates)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    started = perf_counter()
    if (out / 'complete.json').exists():
        return
    manifest, rows = alignment(out)
    jobs, names = [], set()
    for selection in manifest['participants']:
        path, mapping, segment = files_for(selection)
        channels = mapped_channels(json.loads(mapping.read_text()))
        names.update(c['name'] for c in channels if c['modality'] == 'EEG')
        use = rows.loc[rows.participant_id.eq(selection['participant_id']) & rows.day.eq(selection['day'])]
        jobs.append((selection, use[['slot', 'window_relative_start_s', 'window_relative_end_s']].itertuples(index=False, name=None)))
    jobs = [(selection, list(windows)) for selection, windows in jobs]
    channels = {name: i for i, name in enumerate(sorted(names))}
    dims = (len(rows), len(channels))
    for name, shape, dtype in [('wave', (*dims, FS*SECONDS), 'float32'), ('spectral', (*dims, 80), 'float32'),
                               ('available', dims, 'bool')]:
        mm = np.lib.format.open_memmap(out / f'{name}.npy', mode='w+', dtype=dtype, shape=shape)
        del mm
    print(json.dumps(dict(rows=len(rows), channels=len(channels), sessions=len(jobs))), flush=True)
    finished, trials, included = 0, 0, 0
    recording_seconds, native_rates = [], set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract_recording, out, job, channels) for job in jobs]
        for task in as_completed(futures):
            n, good, elapsed, rates = task.result()
            recording_seconds.append(elapsed)
            native_rates.update(rates)
            finished += 1
            trials += n
            included += good
            if finished % 10 == 0 or finished == len(jobs):
                seconds = perf_counter()-started
                print(json.dumps(dict(sessions=finished, remaining=len(jobs)-finished,
                                      trials=trials, elapsed_s=round(seconds, 2),
                                      eta_s=round(seconds/finished*(len(jobs)-finished), 2))), flush=True)
    available = np.load(out / 'available.npy')
    if trials != len(rows) or not available.any(axis=1).all():
        raise ValueError('EEG extraction lost a trial from the frozen evaluation panel')
    coverage = rows.groupby('participant_split').participant_id.nunique().to_dict()
    result = dict(trials=trials, sessions=len(jobs), channels=list(channels), sampling_hz=FS,
                  channel_observations=included, participant_coverage=coverage,
                  native_eeg_rates_hz=sorted(native_rates), median_recording_s=float(np.median(recording_seconds)),
                  elapsed_s=round(perf_counter()-started, 2),
                  source_manifest_sha256=sha256(MANIFEST),
                  rows_sha256=sha256(out / 'rows.csv'), panels_sha256=sha256(out / 'panels.json'))
    (out / 'complete.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
