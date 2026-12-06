from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "analysis"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
LABELS = ROOT / "sample" / "labels_train.csv"
RATINGS = ["rating_arousal", "rating_valence"]
SENSORY = ["lum_mean", "lum_sd", "motion_mean", "motion_peak", "loud_mean", "loud_peak"]
KEYS = ["participant_id", "day", "start_marker"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_labels(path=LABELS):
    d = pd.read_csv(path, na_values=["TESTSUBJECT"])
    d["theme"] = d.video.str.rsplit("_", n=1).str[0]
    return d


def load_trials(paths, labels=LABELS):
    trials = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    rated = load_labels(labels).dropna(subset=RATINGS).reset_index(names="label_row")
    return trials.merge(rated[KEYS + ["label_row", "video", "theme", *RATINGS]], on=KEYS)


def physio_columns(d):
    return [c for c in d.columns if c.split("_")[0] in {"ecg", "gsr", "resp", "pupil", "eeg"} and c != "pupil_valid"]


def split_half(w, y, rng, reps=200):
    w = w[w.groupby("video")[y].transform("count") >= 2]
    size = w.groupby("video")[y].transform("size")
    out = []
    for _ in range(reps):
        half = w.assign(u=rng.random(len(w))).groupby("video").u.rank(method="first") <= size / 2
        r = w[half].groupby("video")[y].mean().corr(w[~half].groupby("video")[y].mean())
        out.append(2 * r / (1 + r))
    return np.array(out)


def within(d, cols, by="participant_id", scale=True):
    g = d.groupby(by)[cols]
    centred = d[cols] - g.transform("mean")
    return centred / g.transform("std") if scale else centred


def style():
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 1.5, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, name, folder=FIG):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200)
    plt.close(fig)
