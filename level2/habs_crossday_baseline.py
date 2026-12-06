#!/usr/bin/env python3
"""Evaluate matched cross-day arousal calibration in the frozen training scope."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from crossday_design import (
    REVISION, build_manifest, build_tasks, coverage, distribution, join_ledger,
    load_annotations, load_inventory, order_population, save_private, temporal_rows,
)

B0 = 'global_mean'
B1 = 'stimulus'
B2 = 'stimulus_prior_day_rating_offset'
B3 = 'stimulus_same_day_rating_offset'


def stimulus_predictions(src, dst, target='rating_arousal', shrink=5.):
    """Fixed global/theme/video partial pooling, with the destination's theme."""
    if src.empty:
        raise ValueError('Empty population training set')
    global_mean = float(src[target].mean())
    theme = src.groupby('video_theme')[target].agg(['sum', 'count'])
    theme_mean = (theme['sum'] + shrink * global_mean) / (theme['count'] + shrink)
    video = src.groupby('video')[target].agg(['sum', 'count'])
    parent = dst.video_theme.map(theme_mean).fillna(global_mean)
    count = dst.video.map(video['count']).fillna(0)
    total = dst.video.map(video['sum']).fillna(0)
    return ((total + shrink * parent) / (count + shrink)).to_numpy(float), global_mean


def measure(y, prediction):
    pred = np.clip(prediction, 1, 9)
    errors = np.abs(y - pred)
    rho = (float(np.corrcoef(rankdata(y), rankdata(pred))[0, 1])
           if np.unique(y).size > 1 and np.unique(pred).size > 1 else None)
    return len(y), float(errors.sum()), float(errors.mean()), rho


def paired_summary(delta, bootstraps=4000):
    delta = np.asarray(delta, dtype=float)
    summary = {'delta_macro_mae': float(delta.mean()), 'better_ids': int((delta < -1e-10).sum()),
               'tied_ids': int((np.abs(delta) <= 1e-10).sum()),
               'worse_ids': int((delta > 1e-10).sum())}
    if len(delta) >= 2:
        indices = np.random.default_rng(2026).integers(len(delta), size=(bootstraps, len(delta)))
        summary['id_bootstrap_95pct'] = np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()
    return summary


def row_digest(parts):
    rows = sorted(str(r) for part in parts for r in part.row_id)
    return hashlib.sha256('\n'.join(rows).encode()).hexdigest()


def evaluate(data, tasks, ks, strategy='usual', heldout_videos=None):
    """LOIO within frozen train. Query labels are read only in the scoring loop."""
    all_query_videos = set().union(*(set(t.query.video) for t in tasks))
    excluded = heldout_videos if heldout_videos is not None else all_query_videos
    pool = data[~data.video.isin(excluded)] if strategy in ('global_video', 'global_catalog') else data
    results = []
    query_rows, source_size, source_ids, source_theme_hits = [], [], [], []
    scored = []
    for task in tasks:
        query = task.query.drop(columns='rating_arousal')
        source = pool[pool.participant_id.ne(task.pid)]
        if strategy == 'fold_video':
            source = source[~source.video.isin(query.video)]
        if source.participant_id.nunique() < 2:
            continue
        if strategy != 'usual' and set(source.video) & set(query.video):
            raise ValueError('Video holdout violated')
        if set(source.participant_id) & {task.pid}:
            raise ValueError('Target ID in source population')
        if set(query.row_id) & (set(task.earlier.row_id) | set(task.fresh.row_id)):
            raise ValueError('Calibration/query overlap')
        predictions, global_mean = stimulus_predictions(source, query)
        prior_pred, _ = stimulus_predictions(source, task.earlier.drop(columns='rating_arousal'))
        fresh_pred, _ = stimulus_predictions(source, task.fresh.drop(columns='rating_arousal'))
        if heldout_videos is not None:
            if not set(query.video) <= heldout_videos:
                raise ValueError('Query video outside held-out catalog')
            if heldout_videos & (set(task.earlier.video) | set(task.fresh.video)):
                raise ValueError('Held-out catalog video in rating calibration')
        scored.append(task)
        query_rows.append(query)
        source_size.append(len(source))
        source_ids.append(source.participant_id.nunique())
        source_theme_hits.append(int(query.video_theme.isin(source.video_theme).sum()))
        for k in ks:
            if task.budget < k:
                raise ValueError('Task does not support all requested doses')
            old = (task.earlier.iloc[:k].rating_arousal.to_numpy(float) - prior_pred[:k]).sum() / (k + 5)
            new = (task.fresh.iloc[:k].rating_arousal.to_numpy(float) - fresh_pred[:k]).sum() / (k + 5)
            models = {B0: np.full(len(query), global_mean), B1: predictions,
                      B2: predictions + old, B3: predictions + new}
            for name, pred in models.items():
                n, error_sum, mae, rho = measure(task.query.rating_arousal.to_numpy(float), pred)
                results.append({'pid': task.pid, 'k': k, 'model': name, 'n': n,
                                'error_sum': error_sum, 'mae': mae, 'rho': rho})
    summary = {'strategy': strategy, 'query_ids': len(scored),
               'query_trials': sum(len(q) for q in query_rows),
               'query_videos': len(set().union(*(set(t.query.video) for t in scored))),
               'query_id_counts_by_cohort': dict(Counter(t.cohort for t in scored)),
               'source_rows_per_fold': distribution(source_size),
               'source_ids_per_fold': distribution(source_ids),
               'query_trials_with_source_theme': sum(source_theme_hits),
               'query_row_sha256': row_digest(query_rows), 'results': [], 'same_day_vs_prior_day': []}
    if not results:
        return summary
    for k, sub in pd.DataFrame(results).groupby('k'):
        pivot = sub.pivot(index='pid', columns='model', values='mae')
        for name, model in sub.groupby('model', sort=False):
            summary['results'].append(
                dict(k=int(k), model=name, participant_macro_mae=float(model.mae.mean()),
                     pooled_mae=float(model.error_sum.sum() / model.n.sum()),
                     participant_mean_spearman=float(model.rho.mean()) if model.rho.notna().any() else None,
                     spearman_ids=int(model.rho.notna().sum()),
                     paired_vs_stimulus=paired_summary(pivot[name] - pivot[B1])))
        summary['same_day_vs_prior_day'].append(dict(k=int(k), **paired_summary(pivot[B3] - pivot[B2])))
    return summary


def run(labels, joins, splits, split_col, data_dir, ks, min_query, strict_video, manifest_limit):
    rows, ids = load_annotations(labels, splits, split_col)
    participants = pd.read_csv(data_dir / 'participants_train.csv', dtype='string',
                               usecols=['participant_id', 'cohort'])
    registered = participants.loc[participants.participant_id.isin(ids)].set_index('participant_id')
    if set(registered.index) != ids or not registered.index.is_unique:
        raise ValueError('Frozen training IDs do not uniquely resolve in participant table')
    if not rows.participant_id.map(registered.cohort).eq(rows.cohort).all():
        raise ValueError('Participant cohort mismatch')
    remote, sessions, inv = load_inventory(data_dir)
    rows['join_reason'] = join_ledger(rows, joins, labels) if joins else 'not_used'
    rows, audit = temporal_rows(rows, sessions, data_dir, remote)
    matched = rows.join_reason.eq('matched_full')
    if matched.any() and not (rows.loc[matched, 'metadata_event'].ge(0) &
                              rows.loc[matched, 'window_in_segment']).all():
        raise ValueError('Matched ledger disagrees with current canonical event timing')
    population = order_population(rows, matched=joins is not None)
    tasks, skips, pairs = build_tasks(population, rows, sessions, ks, min_query)
    primary = [t for t in tasks if t.budget >= max(ks)]
    result = dict(revision=REVISION, input_scope='metadata_matched' if joins else 'annotation_only',
                  split_column=split_col, split_sha256=hashlib.sha256(splits.read_bytes()).hexdigest(),
                  inventory=inv, chronology=audit, person_exclusions=skips,
                  frozen_training_rows=int(rows.scorable.sum()), exposure_rows=len(rows),
                  source_rows=len(population), source_ids=int(population.participant_id.nunique()),
                  min_query=min_query, doses=list(ks),
                  feasibility=coverage(population, tasks, pairs, rows, sessions, ks))
    result['primary'] = evaluate(population, primary, ks)
    if strict_video:
        result['fold_video'] = evaluate(population, primary, ks, 'fold_video')
        result['global_video'] = evaluate(population, primary, ks, 'global_video')
        # Keep a common fixed video catalog out of every fold and both calibration days.
        # This is a covariate restriction inside the frozen participant training scope.
        holdout = {v for v in population.video.unique() if
                   hashlib.sha256(f'crossday-global-video-v1:{v}'.encode()).digest()[0] < 64}
        global_tasks, global_skips, _ = build_tasks(
            population, rows, sessions, ks, min_query, heldout_videos=holdout)
        global_primary = [t for t in global_tasks if t.budget >= max(ks)]
        result['global_catalog'] = evaluate(population, global_primary, ks, 'global_catalog', holdout)
        result['global_catalog']['heldout_catalog_videos'] = len(holdout)
        result['global_catalog']['task_exclusions'] = global_skips
        result['strict_support'] = {str(k): {
            'per_fold': sum(t.budget >= k for t in tasks),
            'global_catalog': sum(t.budget >= k for t in global_tasks),
        } for k in ks}
    manifests = None
    if joins:
        full, missing, stats = build_manifest(primary, sessions, remote, data_dir, max(ks), manifest_limit)
        result['waveform_manifest'] = stats
        manifests = full, missing
    return result, manifests


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--joins', type=Path, help='Exact annotation/event ledger for matched run')
    ap.add_argument('--splits', type=Path, required=True)
    ap.add_argument('--split-col', default='split')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--manifest-out', type=Path)
    ap.add_argument('--missing-out', type=Path)
    ap.add_argument('--manifest-limit', type=int, default=30)
    ap.add_argument('--k', type=int, nargs='+', default=[0, 5, 10])
    ap.add_argument('--min-query', type=int, default=5)
    ap.add_argument('--strict-video', action='store_true')
    args = ap.parse_args()
    if (min(args.k) < 0 or args.min_query < 1 or args.manifest_limit < 1 or
            ((args.manifest_out or args.missing_out) and not args.joins)):
        ap.error('Invalid k, min-query, or manifest without joins')
    os.umask(0o077)
    ks = tuple(sorted(set(args.k)))
    result, manifests = run(args.labels, args.joins, args.splits, args.split_col,
                           args.labels.parent, ks, args.min_query, args.strict_video, args.manifest_limit)
    save_private(args.out, result)
    if args.manifest_out:
        save_private(args.manifest_out, manifests[0])
    if args.missing_out:
        save_private(args.missing_out, manifests[1])
    print(f"{result['input_scope']}: {result['primary']['query_ids']} IDs / "
          f"{result['primary']['query_trials']} queries")
    for item in result['primary']['results']:
        print(f"{item['k']:2d} {item['model']:36s} {item['participant_macro_mae']:.4f}")


if __name__ == '__main__':
    main()
