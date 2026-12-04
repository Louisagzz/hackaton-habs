"""Fit and freeze full-scale linear CDRA, or evaluate a frozen model once on test."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossday_design import PRIVATE, save_private
from crossday_full_design import DOSES, LABELS, LEDGER, MANIFEST, SPLITS, frozen_covariates, sha256
from crossday_linear import CORE, FUSED, STIM, calibrated, source_residuals
from crossday_pilot_alignment import derangements
from habs_crossday_baseline import measure, paired_summary, row_digest, stimulus_predictions
from phase4a_models import matrix

ALPHAS = (10., 100.)


@dataclass
class Panel:
    name: str
    pid: str
    cohort: str
    budget: int
    calibration: dict
    query: pd.DataFrame


def workload(events, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    extraction = json.loads(events.with_name('extraction_internal.json').read_text())
    if not manifest.get('full_scale') or sha256(manifest_path) != extraction['manifest_sha256']:
        raise ValueError('Extraction is not bound to the full-scale manifest')
    if manifest['frozen_split_sha256'] != sha256(SPLITS):
        raise ValueError('Frozen assignments have changed')
    rows = frozen_covariates()
    flags = pd.read_csv(LEDGER, usecols=['row_id', 'rating_pair', 'sentinel_row', 'join_reason']).set_index('row_id')
    mask = rows.row_split.eq(rows.participant_split)
    mask &= rows.row_id.map(flags.rating_pair).eq(True) & rows.row_id.map(flags.sentinel_row).eq(False)
    mask &= rows.row_id.map(flags.join_reason).eq('matched_full')
    rows = rows.loc[mask]
    signal = pd.read_csv(events, low_memory=False)
    keys = ['participant_id', 'day']
    planned = {(s['participant_id'], s['day']) for s in manifest['participants']}
    if set(signal[keys].itertuples(index=False, name=None)) != planned:
        raise ValueError('Scoring requires all sessions in the frozen full manifest')
    if not signal.event_uid.is_unique or not signal.dataset_revision.eq(manifest['revision']).all():
        raise ValueError('Invalid event identities or dataset revision')
    rows = rows.merge(signal.drop(columns='cohort'), on=[*keys, 'start_marker', 'video'],
                      validate='one_to_one')
    ends = pd.read_csv(LABELS.parent / 'markers.csv').set_index('Start Marker')['End Marker']
    valid = rows.window_valid.eq(True) & rows.rest_baseline_prevideo.eq(True)
    valid &= rows.start_marker.map(ends).eq(rows.end_marker)
    for modality in CORE:
        valid &= rows['available_' + modality].eq(True) & rows['rest_available_' + modality].eq(True)
        for norm in (False, True):
            valid &= matrix(rows, modalities=(modality,), normalized=norm).notna().any(axis=1)
    rows = rows.loc[valid].set_index('row_id', drop=False)
    return manifest, rows


def panels(manifest, rows, role):
    def retained(ids):
        return [idx for idx in ids if idx in rows.index]

    result = []
    for entry in manifest['pairs']:
        if entry['split'] != role:
            continue
        pid = entry['participant_id']
        subject = rows.loc[rows.participant_id.eq(pid)].sort_values(['day', 'window_relative_start_s'])
        if subject.duplicated(['day', 'window_relative_start_s']).any():
            continue
        for item in entry['panels']:
            query_ids = retained(item['query_row_ids'])
            if len(query_ids) < 5:
                continue
            query = rows.loc[query_ids]
            if query.day.nunique() != 1:
                raise ValueError('Query panel crosses recording sessions')
            day = query.day.iloc[0]
            first_query = query.window_relative_start_s.min()
            fresh = subject.index[subject.day.eq(day) &
                                  subject.window_relative_start_s.lt(first_query)].tolist()
            maximum = min(max(item['supported_doses']), 20)
            if item['name'] == 'day3':
                first = subject.index[subject.day.eq(1)].tolist()
                second = subject.index[subject.day.eq(2)].tolist()
                cal = {'previous': lambda k: first[:k],
                       'pooled_days': lambda k: first[:k//2] + second[:(k+1)//2],
                       'same_day': lambda k: fresh[:k]}
                name = 'day_3'
            else:
                first = subject.index[subject.day.eq(entry['days'][0])].tolist()
                cal = {'previous': lambda k: first[:k], 'same_day': lambda k: fresh[:k]}
                name = 'day_' + '_'.join(map(str, entry['days'][:2]))
                name += '_k20' if item['name'].endswith('k20') else '_k10'
            eligible = [k for k in DOSES if k <= maximum and all(len(f(k)) == k for f in cal.values())]
            # Keep one query panel and one participant set across all reported doses.
            targets = [(name, 20 if name.endswith('k20') else 10)]
            if name == 'day_3':
                targets = [('day_3_k10', 10), ('day_3_k20', 20)]
            for panel_name, target in targets:
                if target not in eligible:
                    continue
                calibration = {k: {arm: f(k) for arm, f in cal.items()} for k in DOSES if k <= target}
                cal_ids = {i for arms in calibration.values() for ids in arms.values() for i in ids}
                if not rows.loc[list(set(query_ids) | cal_ids), 'participant_id'].eq(pid).all():
                    raise ValueError('Panel crosses participant identity')
                if set(query_ids) & cal_ids:
                    raise ValueError('Calibration contains a query trial')
                result.append(Panel(panel_name, pid, entry['cohort'], target, calibration, rows.loc[query_ids]))
    return result


def rating_values(ids):
    """Read only designated row values after routing and authorization."""
    ids = set(ids)
    found = {}
    with LABELS.open(newline='') as stream:
        reader = csv.reader(stream)
        column = next(reader).index('rating_arousal')
        for row_id, row in enumerate(reader):
            if row_id in ids:
                value = float(row[column])
                if not 1 <= value <= 9:
                    raise ValueError('Designated rating is outside the arousal scale')
                found[row_id] = value
    if found.keys() != ids:
        raise ValueError('Missing designated rating rows')
    return pd.Series(found, dtype=float)


@dataclass
class Expert:
    modalities: tuple
    normalized: bool
    transform: object
    model: object

    def features(self, frame):
        design = matrix(frame, modalities=self.modalities, normalized=self.normalized)
        transformed = self.transform.transform(design)
        return pd.DataFrame(transformed, index=frame.index), pd.Series(
            self.model.predict(transformed), index=frame.index)


def gsr_valid(frame):
    return (frame.available_gsr.eq(True) & frame.rest_available_gsr.eq(True) &
            matrix(frame, modalities=('gsr',), normalized=True).notna().any(axis=1))


def fit(source):
    models = {}
    residual = source_residuals(source)
    configs = [('raw', CORE, False), ('rest', CORE, True), ('eeg', ('eeg',), True),
               ('resp', ('resp',), True), ('gsr', FUSED, True)]
    for name, modalities, norm in configs:
        frame = source if name != 'gsr' else source.loc[gsr_valid(source)]
        if frame.participant_id.nunique() < 2:
            continue
        x = matrix(frame, modalities=modalities, normalized=norm)
        tf = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
        ridge = Ridge(alpha=100).fit(tf.fit_transform(x), residual.loc[frame.index])
        models[name] = Expert(modalities, norm, tf, ridge)
    return models


def predict(source, models, frame, query, ids, alpha):
    cal = frame.loc[ids]
    st, avg = stimulus_predictions(source, query[STIM])
    st_cal, _ = stimulus_predictions(source, cal[STIM])
    offset = (cal.rating_arousal.to_numpy() - st_cal).sum() / (len(cal) + 5)
    preds = {'global_mean': np.full(len(query), avg), 'stimulus': st, 'ratings_only': st + offset}
    for name, expert in models.items():
        if name == 'gsr':
            continue
        x, pop = expert.features(pd.concat([cal, query]))
        population = pop.loc[query.index].to_numpy()
        adjust = calibrated(cal, query, st_cal, x, pop, alpha=alpha)
        preds['population_' + name] = st + population
        preds['ratings_population_' + name] = st + offset + population
        preds['cdra_' + name] = st + offset + population + adjust
    return preds, st + offset


def score(source, models, rows, tasks, labels, alpha, controls=True, same_day=True, paired_mae=None):
    rng = np.random.default_rng(2026)
    rated = pd.concat([rows, labels.reindex(rows.index).rename('rating_arousal')], axis=1)
    out, aligned, gsr_matches, identity = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for task in tasks:
        identity[task.name].append(task.query)
        perm = derangements(task.query, rng)[0] if controls else None
        for k, arms in task.calibration.items():
            for arm, indices in arms.items():
                if arm == 'same_day' and not same_day:
                    continue
                predictions, prior = predict(source, models, rated, task.query, indices, alpha)
                y = labels.loc[task.query.index].to_numpy()
                key = (task.name, k, arm)
                for name, values in predictions.items():
                    n, total, mae, rho = measure(y, values)
                    squared = float(np.square(y - np.clip(values, 1, 9)).sum())
                    out[key].append((task.pid, task.cohort, name, n, total, mae, rho, squared))
                if controls:
                    effect = predictions['cdra_rest'] - prior
                    null = np.abs(y - np.clip(prior + effect[perm], 1, 9)).mean(axis=1)
                    aligned[key].append((measure(y, predictions['cdra_rest'])[2], null))
                    if 'gsr' in models:
                        cal = rated.loc[indices]
                        has_gsr = gsr_valid(task.query)
                        if has_gsr.any() and gsr_valid(cal).all():
                            query_gsr = task.query.loc[has_gsr]
                            x, pop = models['gsr'].features(pd.concat([cal, query_gsr]))
                            st_cal, _ = stimulus_predictions(source, cal[STIM])
                            effect = pop.loc[query_gsr.index].to_numpy()
                            effect = effect + calibrated(cal, query_gsr, st_cal, x, pop, alpha=alpha)
                            gsr_y = labels.loc[query_gsr.index].to_numpy()
                            fused = prior[has_gsr.to_numpy()] + effect
                            base = predictions['cdra_rest'][has_gsr.to_numpy()]
                            gsr_matches[key].append((len(gsr_y), measure(gsr_y, fused)[2], measure(gsr_y, base)[2]))
    results = []
    for (name, k, arm), records in out.items():
        key = (name, k, arm)
        d = pd.DataFrame(records, columns=['pid', 'cohort', 'model', 'n', 'total', 'mae', 'rho', 'squared'])
        mae = d.pivot(index='pid', columns='model', values='mae')
        if paired_mae is not None:
            paired_mae[key] = mae
        comparisons = []
        for recipe, model in d.groupby('model'):
            comparisons.append(dict(model=recipe, macro_mae=float(model.mae.mean()),
                pooled_mae=float(model.total.sum()/model.n.sum()), rmse=float(np.sqrt(model.squared.sum()/model.n.sum())),
                within_id_spearman=float(model.rho.mean()) if model.rho.notna().any() else None,
                paired_vs_stimulus=paired_summary(mae[recipe]-mae['stimulus'])))
        record = dict(panel=name, dose=k, calibration=arm, ids=len(mae),
                      queries=int(d.loc[d.model.eq('stimulus'), 'n'].sum()),
                      query_row_sha256=row_digest(identity[name]), cohort_ids=dict(Counter(d.drop_duplicates('pid').cohort)),
                      metrics=comparisons, cdra_vs_ratings=paired_summary(mae['cdra_rest']-mae['ratings_only']),
                      cdra_vs_population_residual=paired_summary(mae['cdra_rest']-mae['ratings_population_rest']))
        if arm == 'same_day' and (name, k, 'previous') in out:
            previous = pd.DataFrame(out[name, k, 'previous'],
                         columns=['pid', 'cohort', 'model', 'n', 'total', 'mae', 'rho', 'squared'])
            prev = previous.pivot(index='pid', columns='model', values='mae')
            record['same_day_vs_previous'] = {recipe: paired_summary(mae[recipe] - prev[recipe]) for recipe in mae}
        if aligned[key]:
            null = np.array([r[1] for r in aligned[key]])
            record['alignment'] = dict(mean_misaligned_mae=float(null.mean()),
                paired_aligned_vs_misaligned=paired_summary(np.array([r[0] for r in aligned[key]])-null.mean(axis=1)),
                misaligned_draws_macro_mae=null.mean(axis=0).tolist())
        if gsr_matches[key]:
            record['gsr_matched'] = dict(ids=len(gsr_matches[key]), queries=sum(v[0] for v in gsr_matches[key]),
                fused_macro_mae=float(np.mean([v[1] for v in gsr_matches[key]])),
                core_macro_mae=float(np.mean([v[2] for v in gsr_matches[key]])),
                fused_vs_core=paired_summary([v[1] - v[2] for v in gsr_matches[key]]))
        results.append(record)
    return results


def allowed_labels(tasks, same_day):
    return {i for task in tasks for i in task.query.index} | {
        i for task in tasks for arms in task.calibration.values() for arm, indices in arms.items()
        if same_day or arm != 'same_day' for i in indices
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--events', type=Path, default=PRIVATE / 'full_extraction/event_features_internal.csv')
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p.add_argument('--out', type=Path, default=PRIVATE / 'full_linear')
    args = p.parse_args()
    os.umask(0o077)
    manifest, frame = workload(args.events, args.manifest)
    inputs = dict(manifest_sha256=sha256(args.manifest), features_sha256=sha256(args.events))
    tasks = panels(manifest, frame, 'validation')
    if not tasks:
        p.error('No eligible matched query panels after signal QC')
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = args.out / 'frozen.json'
    checkpoint = args.out / 'linear.joblib'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['inputs'] != inputs or saved['checkpoint_sha256'] != sha256(checkpoint):
            p.error('Frozen linear model differs from the requested inputs')
        return
    train = frame.loc[frame.participant_split.eq('train')].copy()
    complete = train.groupby('participant_id').day.nunique()
    train = train.loc[train.participant_id.isin(complete[complete.ge(2)].index)]
    if train.participant_id.nunique() < 3:
        p.error('Insufficient complete training IDs after signal QC')
    train['rating_arousal'] = rating_values(train.index)
    experts = fit(train)
    labels = rating_values(allowed_labels(tasks, same_day=True))
    tuning = [t for t in tasks if t.name == 'day_1_2_k10']
    if not tuning:
        p.error('No independent Day 1 to Day 2 k=10 validation panel')
    criterion = {}
    for alpha in ALPHAS:
        r = score(train, experts, frame, tuning, labels, alpha, controls=False)
        endpoint = next(x for x in r if x['dose'] == 10 and x['calibration'] == 'previous')
        criterion[alpha] = next(m['macro_mae'] for m in endpoint['metrics'] if m['model'] == 'cdra_rest')
    alpha = min(ALPHAS, key=lambda a: (criterion[a], -a))
    validation = score(train, experts, frame, tasks, labels, alpha)
    stim_train, _ = stimulus_predictions(train, train[STIM])
    _, pop_train = experts['rest'].features(train)
    training_error = train.assign(stimulus_error=np.abs(train.rating_arousal-stim_train),
                                  population_error=np.abs(train.rating_arousal-np.clip(stim_train+pop_train, 1, 9)))
    save_private(args.out / 'training.json', dict(
        fit_ids=int(train.participant_id.nunique()), fit_trials=len(train),
        in_sample_macro_mae=training_error.groupby('participant_id')[['stimulus_error','population_error']].mean().mean().to_dict()))
    save_private(args.out / 'validation.json', validation)
    # Keep only the sufficient source variables needed by the stimulus reference.
    payload = {name: (e.modalities, e.normalized, e.transform, e.model) for name, e in experts.items()}
    joblib.dump((train[STIM + ['rating_arousal']], payload), checkpoint)
    checkpoint.chmod(0o600)
    save_private(marker, dict(inputs=inputs, checkpoint_sha256=sha256(checkpoint),
                              adaptation_alpha=alpha, validation_grid=criterion,
                              test_calibration='previous_or_pooled_days_only', train_ids=train.participant_id.nunique(), train_trials=len(train)))
    from crossday_full_figures import render
    render({'linear': validation}, args.out, 'validation')


if __name__ == '__main__':
    main()
