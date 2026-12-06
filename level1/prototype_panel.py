"""Step 3, level 1: does the mean physiology of a panel predict the emotional impact of unseen videos
beyond their sensory properties?

Usage: python level1/prototype_panel.py TRIALS_CSV [TRIALS_CSV ...] --videos VIDEO_FEATURES_CSV
       [--labels labels_train.csv] [--perms 1000] [--paper]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FIG, INK2, LABELS, OUT, PALETTE, RATINGS, SENSORY, load_trials, physio_columns, save, split_half, style, within

ALPHAS = np.logspace(-2, 4, 25)
rng = np.random.default_rng(0)


def oof(X, y, groups, folds):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS))
    pred = np.empty(len(y))
    for train, test in GroupKFold(folds).split(X, y, groups):
        pred[test] = model.fit(X[train], y[train]).predict(X[test])
    return pred


def null_r2(fixed, shuffled, y, groups, folds, n):
    out = []
    for _ in range(n):
        X = np.hstack([fixed, shuffled[rng.permutation(len(y))]])
        out.append(r2_score(y, oof(X, y, groups, folds)))
    return np.array(out)


def bootstrap(themes, y, preds, n=2000):
    rows = {t: np.flatnonzero(themes == t) for t in np.unique(themes)}
    keys = list(rows)
    out = []
    for _ in range(n):
        idx = np.concatenate([rows[keys[k]] for k in rng.integers(len(keys), size=len(keys))])
        out.append({name: r2_score(y[idx], p[idx]) for name, p in preds.items()})
    return pd.DataFrame(out)


def plot(res, folder):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2), sharey=True)
    for ax, y, title in zip(axes, RATINGS, ["Arousal", "Valence"]):
        r = res[res.target == y].iloc[::-1]
        ax.barh(r.model, r.r2, xerr=[r.r2 - r.r2_lo, r.r2_hi - r.r2], color=PALETTE[0], height=0.6,
                error_kw={"lw": 1, "ecolor": INK2})
        ax.axvline(r.ceiling.iloc[0], color=INK2, ls="--", lw=1, label="Reliability ceiling of the target")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set(title=title, xlabel="Out-of-sample $R^2$ (unseen themes)")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08))
    save(fig, "fig3_level1_models", folder)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trials", nargs="+")
    p.add_argument("--videos", required=True)
    p.add_argument("--labels", default=LABELS)
    p.add_argument("--perms", type=int, default=1000)
    p.add_argument("--paper", action="store_true")
    a = p.parse_args()
    d = load_trials(a.trials, a.labels)
    physio = physio_columns(d)
    z = d[["participant_id", "video", "theme"]].join(within(d, physio + RATINGS))
    v = (z.drop(columns="participant_id").groupby(["video", "theme"]).mean()
         .join(z.groupby("video").size().rename("viewers")).reset_index()
         .merge(pd.read_csv(a.videos)[["video", *SENSORY]], on="video"))
    themes, folds = v.theme.to_numpy(), min(10, v.theme.nunique())
    sets = {"S": SENSORY, "P": physio, "S+P": SENSORY + physio,
            "P without pupil": [c for c in physio if not c.startswith("pupil")]}
    print(f"{d.participant_id.nunique()} participants, {len(d)} trials, {len(v)} videos, "
          f"{v.theme.nunique()} themes, {v.viewers.median():.0f} viewers per video (median)")
    rows = []
    for y in RATINGS:
        target = v[y].to_numpy()
        preds = {name: oof(v[cols].to_numpy(), target, themes, folds) for name, cols in sets.items()}
        boot = bootstrap(themes, target, preds)
        boot["S+P minus S"] = boot["S+P"] - boot["S"]
        ceiling = np.nanmean(split_half(z, y, rng))
        nulls = {"S": null_r2(np.empty((len(v), 0)), v[SENSORY].to_numpy(), target, themes, folds, a.perms),
                 "P": null_r2(np.empty((len(v), 0)), v[physio].to_numpy(), target, themes, folds, a.perms),
                 "S+P minus S": null_r2(v[SENSORY].to_numpy(), v[physio].to_numpy(), target, themes, folds, a.perms)}
        scores = {name: r2_score(target, pred) for name, pred in preds.items()}
        scores["S+P minus S"] = scores["S+P"] - scores["S"]
        for name, score in scores.items():
            null = nulls.get(name)
            if name == "S+P minus S":
                null = null - scores["S"]
            rows.append({"target": y, "model": name, "n_videos": len(v), "r2": score,
                         "r2_lo": boot[name].quantile(0.025), "r2_hi": boot[name].quantile(0.975),
                         "p_perm": np.nan if null is None else (1 + (null >= score).sum()) / (1 + len(null)),
                         "ceiling": ceiling})
    res = pd.DataFrame(rows)
    checks = []
    for col in ["pupil_mean", "pupil_delta"]:
        ok = v[[col, "lum_mean"]].dropna()
        if len(ok) > 3:
            checks.append({"pupil_feature": col, "r_with_lum_mean": pearsonr(ok[col], ok.lum_mean)[0],
                           "p": pearsonr(ok[col], ok.lum_mean)[1], "n_videos": len(ok)})
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "level1_results.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "level1_pupil_luminance.csv", index=False)
    v.to_csv(OUT / "level1_videos.csv", index=False)
    style()
    plot(res[res.model != "S+P minus S"], FIG if a.paper else OUT)
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(checks).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
