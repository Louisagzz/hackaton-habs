"""Step 0, ratings only: variance decomposition and reliability of video means.

Usage: python level1/ratings_structure.py [labels_train.csv]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter
from sklearn.model_selection import GroupKFold

from common import INK, INK2, LABELS, OUT, PALETTE, RATINGS, TAB, load_labels, save, split_half, style, within

SIZES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40]
TICKS = [1, 2, 3, 5, 10, 20, 40]
REPS = 200
QAISAR = {"rating_arousal": 0.32, "rating_valence": 0.74}
rng = np.random.default_rng(0)


def components(d, y):
    model = smf.mixedlm(f"{y} ~ 1", d, groups=np.ones(len(d)), re_formula="0",
                        vc_formula={"video": "0 + C(video)", "person": "0 + C(participant_id)"})
    fit = model.fit(reml=True)
    return dict(zip(model.exog_vc.names, fit.vcomp)) | {"residual": fit.scale}


def eta2(d, y):
    within_video = d[y] - d.groupby("video")[y].transform("mean")
    return 1 - (within_video ** 2).sum() / ((d[y] - d[y].mean()) ** 2).sum()


def r2_new_people(d, y, k=5):
    sse = sst = 0
    for train, test in GroupKFold(k).split(d, groups=d.participant_id):
        a, b = d.iloc[train], d.iloc[test]
        pred = b.video.map(a.groupby("video")[y].mean()).fillna(a[y].mean())
        sse += ((b[y] - pred) ** 2).sum()
        sst += ((b[y] - a[y].mean()) ** 2).sum()
    return 1 - sse / sst


def random_rank(w):
    return w.assign(u=rng.random(len(w))).groupby("video").u.rank(method="first")


def two_panels(w, y, n):
    out = []
    for _ in range(REPS):
        rank = random_rank(w)
        a = w[rank <= n].groupby("video")[y].mean()
        b = w[(rank > n) & (rank <= 2 * n)].groupby("video")[y].mean()
        out.append(a.corr(b))
    return np.array(out)


def write_table(res):
    r = res.set_index("rating")
    pct = "{:.1%}".format
    rows = [
        (r"Video variance $\sigma^2_v$", "var_video", "{:.2f}".format),
        (r"Person variance $\sigma^2_p$", "var_person", "{:.2f}".format),
        (r"Residual variance $\sigma^2_\varepsilon$", "var_residual", "{:.2f}".format),
        (r"Video share $\sigma^2_v/(\sigma^2_v+\sigma^2_p+\sigma^2_\varepsilon)$", "share_video", pct),
        (r"Person share $\sigma^2_p/(\sigma^2_v+\sigma^2_p+\sigma^2_\varepsilon)$", "share_person", pct),
        (r"Video $\eta^2$, in-sample", "eta2_video", pct),
        (r"Video $\eta^2$, in-sample, person-centred ratings", "eta2_video_centred", pct),
        (r"$R^2$ of the video mean for unseen people (5-fold)", "r2_new_people", pct),
        (r"Viewers per video (mean)", "viewers_per_video", "{:.0f}".format),
        (r"Panel size for reliability 0.8", "n_for_08", "{:.1f}".format),
        (r"Video share reported in the team EDA", "qaisar", "{:.0%}".format),
    ]
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Quantity & Arousal & Valence \\", r"\midrule"]
    lines += [f"{name} & {fmt(r.loc[RATINGS[0], key])} & {fmt(r.loc[RATINGS[1], key])} \\\\" for name, key, fmt in rows]
    rel = [f"{r.loc[y, 'reliability']:.3f} [{r.loc[y, 'reliability_lo']:.3f}, {r.loc[y, 'reliability_hi']:.3f}]" for y in RATINGS]
    lines += [f"Split-half reliability, full panel (Spearman--Brown) & {rel[0]} & {rel[1]} \\\\", r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "step0.tex").write_text("\n".join(lines).replace("%", r"\%") + "\n")


def plot_shares(res):
    fig, ax = plt.subplots(figsize=(6.3, 1.45))
    names = {"video": r"Video $v_j$", "person": r"Person $p_i$", "residual": r"Residual $\varepsilon_{ij}$"}
    for i, r in res.iterrows():
        left = 0
        for (key, name), color in zip(names.items(), PALETTE):
            share = r[f"share_{key}"]
            ax.barh(i, share, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5,
                    label=name if i == 0 else None)
            if share >= 0.05:
                ax.text(left + share / 2, i, f"{share:.0%}", ha="center", va="center", color=INK)
            left += share
    ax.set(xlim=(0, 1), yticks=[0, 1], yticklabels=["Arousal", "Valence"],
           xlabel="Share of rating variance (crossed random-effects model, REML)")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2)
    save(fig, "fig1_variance_shares")


def plot_curve(res, curve):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    grid = np.geomspace(1, SIZES[-1], 200)
    for ax, (_, r), title in zip(axes, res.iterrows(), ["Arousal", "Valence"]):
        for kind, color, noise, shift in [("centred", PALETTE[0], r.var_residual, 0.96),
                                          ("raw", PALETTE[1], r.var_person + r.var_residual, 1.04)]:
            q = curve[(curve.rating == r.rating) & (curve.kind == kind)]
            ax.plot(grid, r.var_video / (r.var_video + noise / grid), color=color, lw=1, ls="--")
            ax.errorbar(q.n * shift, q.r, yerr=[q.r - q.lo, q.hi - q.r], fmt="o", ms=4, lw=1, color=color)
        ax.axhline(0.8, color=INK2, lw=0.6, ls=":")
        ax.set(xscale="log", ylim=(0, 1), title=title, xlabel="Panel size $n$ (viewers per video)")
        ax.set_xticks(TICKS, [str(n) for n in TICKS])
        ax.xaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Reliability of a panel mean\n(correlation of two panels)")
    handles = [Line2D([], [], color=PALETTE[0], marker="o", ms=4, lw=0, label="Person-centred ratings"),
               Line2D([], [], color=PALETTE[1], marker="o", ms=4, lw=0, label="Raw ratings"),
               Line2D([], [], color=INK2, lw=1, ls="--", label="Theory from REML components")]
    fig.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(0.06, 0.97))
    save(fig, "fig2_panel_reliability")


def main(path=LABELS):
    d = load_labels(path).dropna(subset=RATINGS)
    w = d.groupby(["participant_id", "video"], as_index=False)[RATINGS].mean()
    centred = [y + "_c" for y in RATINGS]
    w[centred] = within(w, RATINGS, scale=False).to_numpy()
    big = w[w.groupby("video").participant_id.transform("size") >= 2 * SIZES[-1]]
    rows, curve = [], []
    for y in RATINGS:
        c = components(d, y)
        total = sum(c.values())
        rel = split_half(w, y + "_c", rng, REPS)
        rows.append({"rating": y, **{f"var_{k}": v for k, v in c.items()},
                     **{f"share_{k}": v / total for k, v in c.items()},
                     "eta2_video": eta2(d, y), "eta2_video_centred": eta2(w, y + "_c"),
                     "r2_new_people": r2_new_people(d, y), "reliability": rel.mean(),
                     "reliability_lo": np.quantile(rel, 0.025), "reliability_hi": np.quantile(rel, 0.975),
                     "viewers_per_video": w.groupby("video").size().mean(),
                     "n_for_08": 4 * c["residual"] / c["video"],
                     "n_for_08_raw": 4 * (c["person"] + c["residual"]) / c["video"], "qaisar": QAISAR[y]})
        for kind, col in [("centred", y + "_c"), ("raw", y)]:
            for n in SIZES:
                r = two_panels(big, col, n)
                curve.append({"rating": y, "kind": kind, "n": n, "r": r.mean(),
                              "lo": np.quantile(r, 0.025), "hi": np.quantile(r, 0.975)})
    res, curve = pd.DataFrame(rows), pd.DataFrame(curve)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "step0_ratings.csv", index=False)
    curve.to_csv(OUT / "step0_panel_curve.csv", index=False)
    style()
    write_table(res)
    plot_shares(res)
    plot_curve(res, curve)
    print(f"{big.video.nunique()} videos with >= {2 * SIZES[-1]} viewers used for the panel curve")
    print(res.set_index("rating").T.to_string())
    print(curve.pivot_table(index="n", columns=["rating", "kind"], values="r").round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
