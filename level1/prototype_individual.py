"""Level 2: does a viewer's physiology on one trial predict eps_ij, the part of their rating that
the video effect v_j and their own effect p_i do not explain? Evaluated on unseen participants.

Usage: python level1/prototype_individual.py TRIALS_CSV [TRIALS_CSV ...] [--labels labels_train.csv] [--perms 1000]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LABELS, OUT, RATINGS, load_labels, load_trials, physio_columns, within

ALPHAS = np.logspace(-2, 4, 25)
rng = np.random.default_rng(0)


def residuals(rated, y, train_people):
    centred = rated[y] - rated.groupby("participant_id")[y].transform("mean")
    video = rated.video.map(centred[rated.participant_id.isin(train_people)].groupby(rated.video).mean())
    return centred - (video - video.groupby(rated.participant_id).transform("mean"))


def folds_data(d, rated, physio, y, k):
    z = within(d, physio)
    people = d.participant_id.to_numpy()
    for train, test in GroupKFold(k).split(d, groups=people):
        eps = residuals(rated, y, set(rated.participant_id) - set(people[test])).loc[d.label_row].to_numpy()
        typical = z.iloc[train].groupby(d.video.iloc[train].to_numpy()).mean()
        X = (z - typical.reindex(d.video).fillna(0).to_numpy()).to_numpy()
        yield train, test, X, eps


def cross_validate(d, rated, physio, y, k, shuffle=False):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS))
    truth, pred = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for train, test, X, eps in folds_data(d, rated, physio, y, k):
        if shuffle:
            eps = pd.Series(eps).groupby(d.participant_id.to_numpy()).transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
        train = train[np.isfinite(eps[train])]
        model.fit(X[train], eps[train])
        truth[test], pred[test] = eps[test], model.predict(X[test])
    ok = np.isfinite(truth)
    return truth[ok], pred[ok], d.participant_id.to_numpy()[ok]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trials", nargs="+")
    p.add_argument("--labels", default=LABELS)
    p.add_argument("--perms", type=int, default=1000)
    a = p.parse_args()
    d = load_trials(a.trials, a.labels)
    rated = load_labels(a.labels).dropna(subset=RATINGS)
    physio = physio_columns(d)
    k = min(10, d.participant_id.nunique())
    print(f"{d.participant_id.nunique()} participants with physiology, {len(d)} trials, {k} folds by participant")
    rows = []
    for y in RATINGS:
        truth, pred, people = cross_validate(d, rated, physio, y, k)
        score = r2_score(truth, pred)
        null = np.array([r2_score(*cross_validate(d, rated, physio, y, k, shuffle=True)[:2]) for _ in range(a.perms)])
        per_person = pd.DataFrame({"t": truth, "p": pred, "id": people}).groupby("id").apply(lambda g: g.t.corr(g.p))
        rows.append({"target": f"eps of {y}", "n_trials": len(truth), "r2": score, "r": np.corrcoef(truth, pred)[0, 1],
                     "p_perm": (1 + (null >= score).sum()) / (1 + len(null)), "null_r2_95": np.quantile(null, 0.95),
                     "median_r_per_person": per_person.median(), "var_eps": truth.var()})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "level2_results.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
