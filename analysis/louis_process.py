"""Per-trial physiological features for every emotion-video recording in data_dir.

The GPU workflow takes no arguments, so a run is configured by job.json next to this file:
  shard, n_shards  process every n_shards-th recording starting at shard (slices of participants)
  participants     optional list of IDs, to rerun only those recordings
  minutes          time budget: recordings left after it are logged as skipped, not lost
  videos           also compute the sensory video features when data_dir/videos exists

Outputs in out_dir: trials.csv (one row per video trial), log.csv (one row per recording),
video_features.csv (if videos). Local test: habs run --data ./sample --out ./out/local_run
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

from starting_notebooks.bdf_loader import uV_to_uS

HERE = Path(__file__).resolve().parent
BASELINE_S = 2
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
REGIONS = {"frontal": ["af3", "af4", "f3", "fz", "f4"], "posterior": ["p3", "pz", "p4", "po3", "po4", "o1", "o2"]}
EEG = list(dict.fromkeys(sum(REGIONS.values(), [])))
PUPILS = ["pupildiameter_le", "pupildiameter_ri"]
COLUMNS = ["participant_id", "day", "start_marker", "onset_s", "duration_s",
           "ecg_hr", "ecg_hr_change", "ecg_rr_sd", "gsr_delta", "gsr_peak", "gsr_slope",
           "resp_rate", "resp_amp", "pupil_delta", "pupil_mean", "pupil_valid",
           *[f"eeg_{b}_{r}" for r in REGIONS for b in BANDS], "eeg_faa"]


def bandpass(x, fs, low, high):
    return sosfiltfilt(butter(2, (low, high), btype="bandpass", fs=fs, output="sos"), x)


def video_trials(reader):
    onsets, _, texts = reader.readAnnotations()
    codes = pd.to_numeric(pd.Series(texts), errors="coerce").to_numpy()
    trials = []
    for i, code in enumerate(codes):
        if code >= 10100 and code % 2 == 0:
            ends = [onsets[j] for j in range(i + 1, len(codes)) if codes[j] == code + 1]
            if ends:
                trials.append((int(code), onsets[i], ends[0]))
    return trials


def heart(envelope, fs, a, b):
    if envelope is None:
        return {}
    segment = envelope[a:b]
    peaks, _ = find_peaks(segment, distance=round(0.4 * fs), prominence=segment.std())
    rr = np.diff(peaks) / fs
    ok = (rr >= 0.4) & (rr <= 1.5)
    late = peaks[1:][ok] >= (b - a) / 2
    if ok.sum() < 6 or late.all() or not late.any():
        return {}
    hr = 60 / rr[ok]
    return {"ecg_hr": np.median(hr), "ecg_hr_change": hr[late].mean() - hr[~late].mean(),
            "ecg_rr_sd": 1000 * rr[ok].std()}


def skin(gsr, fs, a, b, base):
    if gsr is None or a < base or np.mean(np.diff(gsr[a:b]) == 0) > 0.5:
        return {}
    response = gsr[a:b] - gsr[a - base:a].mean()
    seconds = np.arange(len(response)) / fs
    return {"gsr_delta": response[seconds >= 2].mean(), "gsr_peak": response.max(),
            "gsr_slope": np.polyfit(seconds[::20], response[::20], 1)[0]}


def breathing(resp, peaks, fs, a, b, base):
    if resp is None:
        return {}
    inside = peaks[(peaks >= a - base) & (peaks < b + base)]
    rate = 60 * fs / np.median(np.diff(inside)) if len(inside) > 2 else np.nan
    return {"resp_rate": rate, "resp_amp": resp[a:b].std()}


def pupil_trace(reader, index, record_map, fs, n_master):
    correction = record_map.get("stream_map", {}).get("0", {}).get("Gaze", {}).get("correction")
    if correction is None or not all(p in index for p in PUPILS):
        return None, None
    rate = float(correction.get("EffectiveSamplingFrequency") or correction["SamplingFrequency"])
    onset = float(correction.get("OnsetSeconds") or 0)
    native, filler = round(n_master * rate / fs), round(onset * rate)
    first = min(max(round(onset * fs), 0), n_master - 1)
    times = np.round(np.linspace(first, n_master - 1, native - filler)) / fs
    eyes = []
    for name in PUPILS:
        i = index[name]
        x = reader.readSignal(i, 0, min(native, int(reader.getNSamples()[i])))
        x = np.pad(x, (0, native - len(x)), constant_values=np.nan)[filler:]
        eyes.append(np.where((x > 1) & (x < 9), x, np.nan))
    return times, pd.DataFrame(eyes).mean().to_numpy()


def pupil(times, trace, t0, t1):
    if trace is None:
        return {}
    during, before = trace[(times >= t0) & (times < t1)], trace[(times >= t0 - BASELINE_S) & (times < t0)]
    valid = np.isfinite(during).mean() if len(during) else 0
    if valid < 0.5 or np.isfinite(before).sum() < 10:
        return {"pupil_valid": valid}
    late = trace[(times >= t0 + 1) & (times < t1)]
    return {"pupil_delta": np.nanmean(late) - np.nanmean(before), "pupil_mean": np.nanmean(late),
            "pupil_valid": valid}


def brain(eeg, names, fs, a, b):
    if not names:
        return {}
    f, psd = welch(eeg[:, a:b], fs=fs, nperseg=int(2 * fs))
    power = {band: dict(zip(names, psd[:, (f >= lo) & (f < hi)].mean(axis=1))) for band, (lo, hi) in BANDS.items()}
    row = {f"eeg_{band}_{region}": np.log10(np.mean([power[band][c] for c in chans if c in names]))
           for region, chans in REGIONS.items() if any(c in names for c in chans) for band in BANDS}
    if {"f3", "f4"} <= set(names):
        row["eeg_faa"] = np.log(power["alpha"]["f4"]) - np.log(power["alpha"]["f3"])
    return row


def recording(path):
    participant, day = path.name.split("_")[0], re.search(r"day-(\d+)", path.name)
    map_path = path.with_suffix(".record_map")
    record_map = json.loads(map_path.read_text()) if map_path.exists() else {}
    with pyedflib.EdfReader(str(path)) as reader:
        index = {label.lower(): i for i, label in enumerate(reader.getSignalLabels())}
        fs = reader.getSampleFrequency(0)
        n_master = min(int(reader.getNSamples()[0]), record_map.get("TotalSamples", np.inf))
        signals = {name: reader.readSignal(index[name])[:n_master] for name in [*EEG, "ecg", "resp", "gsr"]
                   if name in index and reader.getSampleFrequency(index[name]) == fs}
        times, trace = pupil_trace(reader, index, record_map, fs, n_master)
        trials = video_trials(reader)
    names = [c for c in EEG if c in signals]
    eeg = np.array([signals[c] for c in names])
    width = round(0.08 * fs)
    envelope, gsr, resp, breaths = None, None, None, None
    if "ecg" in signals:
        envelope = np.convolve(np.abs(bandpass(signals["ecg"], fs, 5, 20)), np.ones(width) / width, mode="same")
    if "gsr" in signals:
        gsr = uV_to_uS(signals["gsr"])
    if "resp" in signals:
        resp = bandpass(signals["resp"], fs, 0.1, 1)
        breaths, _ = find_peaks(resp, distance=round(1.5 * fs), prominence=0.5 * resp.std())
    base = round(BASELINE_S * fs)
    rows = []
    for code, t0, t1 in trials:
        a, b = round(t0 * fs), min(round(t1 * fs), n_master)
        row = {"participant_id": participant, "day": int(day[1]) if day else np.nan, "start_marker": code,
               "onset_s": t0, "duration_s": t1 - t0}
        if b - a >= 3 * fs:
            row |= {**heart(envelope, fs, a, b), **skin(gsr, fs, a, b, base),
                    **breathing(resp, breaths, fs, a, b, base), **pupil(times, trace, t0, t1),
                    **brain(eeg, names, fs, a, b)}
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def process(data_dir: Path, out_dir: Path) -> None:
    job = {"shard": 0, "n_shards": 1, "participants": [], "minutes": 50, "videos": True}
    if (HERE / "job.json").exists():
        job |= json.loads((HERE / "job.json").read_text())
    data_dir, out_dir, start = Path(data_dir), Path(out_dir), time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if job["videos"] and job["shard"] == 0 and (data_dir / "videos").is_dir():
        from analysis.video_features import video_table
        video_table(data_dir / "videos").to_csv(out_dir / "video_features.csv", index=False)
        print(f"video features done in {time.time() - start:.0f} s", flush=True)
    files = sorted(data_dir.glob("PREPROCESSED/P*/P*_task-emotion-video_multimodal.bdf"))
    if job["participants"]:
        files = [f for f in files if f.name.split("_")[0] in job["participants"]]
    files = files[job["shard"]::job["n_shards"]]
    log, first = [], True
    for k, path in enumerate(files):
        if time.time() - start > 60 * job["minutes"]:
            log += [{"file": f.name, "status": "skipped: time budget"} for f in files[k:]]
            break
        tic = time.time()
        try:
            table = recording(path)
            table.to_csv(out_dir / "trials.csv", mode="w" if first else "a", header=first, index=False)
            first = False
            log.append({"file": path.name, "status": "ok", "trials": len(table), "seconds": time.time() - tic})
        except Exception as error:
            log.append({"file": path.name, "status": repr(error), "seconds": time.time() - tic})
        print(f"[{k + 1}/{len(files)}] {path.name}: {log[-1]['status']} in {time.time() - tic:.1f} s", flush=True)
    pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
    print(f"{sum(r['status'] == 'ok' for r in log)} of {len(files)} recordings in {time.time() - start:.0f} s")
