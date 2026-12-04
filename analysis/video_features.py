"""Step 1: sensory properties of each video (luminance, motion, loudness) over the first CLIP_S
seconds, the part shown in a trial (trials last about 10.25 s while the files are longer).

Usage: python analysis/video_features.py VIDEO_DIR [OUT_CSV]
"""
import sys
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

RATE = 16000
CLIP_S = 10.25
OUT = Path(__file__).resolve().parents[1] / "out" / "analysis" / "video_features.csv"


def visual(container, width=64, height=36):
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    frames = np.stack([f.to_ndarray(format="gray", width=width, height=height)
                       for f in container.decode(stream) if f.time < CLIP_S]) / 255
    lum = frames.mean(axis=(1, 2))
    motion = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    return {"lum_mean": lum.mean(), "lum_sd": lum.std(), "motion_mean": motion.mean(),
            "motion_peak": np.percentile(motion, 95), "n_frames": len(frames),
            "fps": float(stream.average_rate), "file_s": float(stream.duration * stream.time_base)}


def audio(container, window=0.1):
    if not container.streams.audio:
        return {"loud_mean": np.nan, "loud_peak": np.nan}
    resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
    chunks = [o.to_ndarray().ravel() for f in container.decode(audio=0) if f.time < CLIP_S
              for o in resampler.resample(f)]
    x = np.concatenate(chunks + [o.to_ndarray().ravel() for o in resampler.resample(None)])[: int(CLIP_S * RATE)]
    n = int(window * RATE)
    rms = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(axis=1))
    return {"loud_mean": 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-6),
            "loud_peak": 20 * np.log10(rms.max() + 1e-6)}


def features(path):
    with av.open(str(path)) as container:
        row = visual(container)
    with av.open(str(path)) as container:
        return {"video": path.name, **row, **audio(container)}


def video_table(folder):
    rows = []
    for path in sorted(Path(folder).rglob("*.mp4")):
        start = time.time()
        try:
            rows.append(features(path) | {"seconds": time.time() - start})
        except Exception as error:
            rows.append({"video": path.name, "error": repr(error)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder, out = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    table = video_table(folder)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.round(3).to_string())
