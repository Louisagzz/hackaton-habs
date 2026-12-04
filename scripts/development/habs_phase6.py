"""Run CPU-only session and trial residual experiments on the frozen Phase 5 scope."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from crossday_full_design import SPLITS, sha256
from habs_crossday_baseline import stimulus_predictions
from habs_phase5_evaluate import interval, read_predictions, s_rho, weights

DOSES = (0, 1, 3, 5, 10)
ALPHAS = (np.inf, 1000., 100., 10.)
PRIMARY = ('rest', 'task', 'simple', 'separate', 'weighted')
JOIN = ['participant_id', 'day', 'video', 'window_relative_start_s']
SESSION = ['participant_id', 'day']
CHANNELS = {
    'resp': ['std', 'iqr', 'robust_amplitude', 'trend_AU_s'],
    'gsr': ['tonic_median', 'tonic_iqr', 'trend_uS_s',
            'candidate_peak_count', 'candidate_peak_prominence_mean'],
}
MATCHED = {
    'respiration': ('eeg', 'resp', 'eeg+resp'),
    'gsr': ('eeg', 'resp', 'gsr', 'eeg+resp', 'eeg+gsr', 'resp+gsr', 'eeg+resp+gsr'),
}


def match_features(path, rows):
    """Match interval provenance and recover the already-extracted rest baseline."""
    task = {m: [f'{m}__{c}' for c in names] for m, names in CHANNELS.items()}
    resting = {m: [f'norm__{c}' for c in cols if 'candidate_peak' not in c]
               for m, cols in task.items()}
    cols = JOIN + ['source_bdf', 'source_metadata', 'source_record_map',
                   'window_valid', 'window_relative_end_s', 'rest_baseline_prevideo']
    cols += [key + m for m in task for key in ('available_', 'rest_available_')]
    cols += [c for m in task for c in task[m] + resting[m]]
    source = rows[JOIN + ['source_bdf', 'source_metadata', 'source_record_map']].copy()
    source['window_relative_start_s'] = source.window_relative_start_s.round(3)
    chunks = pd.read_csv(path, usecols=cols, chunksize=5000)
    events = pd.concat(piece.loc[piece.participant_id.isin(rows.participant_id)]
                       for piece in chunks)
    events['window_relative_start_s'] = events.window_relative_start_s.round(3)
    keys = list(source.columns)
    merged = source.merge(events, on=keys, how='left', validate='one_to_one', sort=False)
    if not merged.window_valid.eq(True).all() or not merged.rest_baseline_prevideo.eq(True).all():
        raise ValueError('Frozen waveform metadata did not match authorized features')
    first = merged.sort_values('window_relative_start_s').groupby(SESSION).head(1)
    group = pd.MultiIndex.from_frame(merged[SESSION])
    baseline, task_features = {}, {}
    for m, features in task.items():
        normal = resting[m]
        original = [c.removeprefix('norm__') for c in normal]
        available = merged['available_' + m].eq(True).to_numpy()
        task_features[m] = np.where(available[:, None], merged[features], np.nan)
        eligible = first['rest_available_' + m].eq(True) & first['available_' + m].eq(True)
        recovered = first[original].to_numpy() - first[normal].to_numpy()
        rest = pd.DataFrame(np.where(eligible.to_numpy()[:, None], recovered, np.nan),
                            index=pd.MultiIndex.from_frame(first[SESSION]))
        baseline[m] = rest.reindex(group).to_numpy()
        # Validate that the reconstructed quantity behaves as a session constant.
        check = merged[original].to_numpy() - merged[normal].to_numpy()
        paired = np.isfinite(baseline[m]) & np.isfinite(check)
        if not np.allclose(baseline[m][paired], check[paired], rtol=1e-8, atol=1e-8):
            raise ValueError('Rest reconstruction inconsistent within session')
    return baseline, task_features, merged.window_relative_end_s.to_numpy()


def past_inputs(values, rows, end):
    """Use only completed, valid recording windows within the same session."""
    adjusted = values.copy()
    counts = np.zeros(len(rows), dtype=int)
    for indices in rows.groupby(SESSION).indices.values():
        onset = rows.window_relative_start_s.to_numpy()[indices]
        indices = indices[np.argsort(onset)]
        for position, idx in enumerate(indices):
            prior = indices[:position]
            prior = prior[(end[prior] <= rows.window_relative_start_s.iat[idx]) &
                          np.isfinite(values[prior]).all(axis=1)][-10:]
            if len(prior):
                adjusted[idx] -= values[prior].mean(axis=0)
            counts[idx] = len(prior)
    return adjusted, counts


def scale_complete(values, fit):
    """Standardize on the training rows, preserving all unavailable rows."""
    valid = np.isfinite(values).all(axis=1)
    scaled = StandardScaler().fit(values[fit])
    result = np.full(values.shape, np.nan)
    result[valid] = scaled.transform(values[valid]).clip(-8, 8)
    if result.shape[1] > 24:
        pca = PCA(n_components=24, svd_solver='randomized', random_state=2026)
        pca.fit(result[fit])
        reduced = np.full((len(values), 24), np.nan)
        reduced[valid] = pca.transform(result[valid])
        return reduced
    return result


def grouped_training_target(rows, fit, fold_no):
    """Out-of-ID stimulus estimates and strictly previous-day rating offsets."""
    residual = np.full(len(rows), np.nan)
    ids = rows.iloc[fit].participant_id.unique()
    rng = np.random.default_rng(9120 + fold_no)
    for held in np.array_split(rng.permutation(ids), 3):
        other = rows.iloc[fit].participant_id.isin(held)
        train, dev = fit[~other], fit[other]
        prior, _ = stimulus_predictions(rows.iloc[train], rows.iloc[dev], target='target')
        residual[dev] = rows.target.to_numpy()[dev] - prior
    adjusted = residual.copy()
    for indices in rows.iloc[fit].groupby('participant_id').groups.values():
        day = rows.day.loc[indices]
        for today in sorted(day.unique())[1:]:
            prev = rows.loc[day[day.eq(today - 1)].index]
            prev = prev.sort_values('window_relative_start_s').index[:10]
            adjusted[day[day.eq(today)].index] -= residual[prev].sum() / (len(prev) + 5)
    return adjusted


def protocol_samples(protocol, rows):
    positions = pd.Series(rows.index, index=rows.row_id)
    samples = []
    for panel in protocol['queries']:
        if panel['name'] != 'day_1_2_k10':
            continue
        query = positions.loc[panel['query']].to_numpy()
        previous = positions.loc[panel['calibration']['10']['previous']].to_numpy()
        if (len(previous) != 10 or len(np.intersect1d(previous, query)) or
                not rows.participant_id.iloc[np.r_[query, previous]].eq(panel['pid']).all() or
                not rows.day.iloc[query].eq(2).all() or not rows.day.iloc[previous].eq(1).all()):
            raise ValueError('Frozen previous-day episode changed')
        for dose in DOSES:
            frozen = panel['calibration'].get(str(dose), {}).get('previous')
            if frozen is not None and not np.array_equal(positions.loc[frozen], previous[:dose]):
                raise ValueError('Dose conflicts with frozen calibration IDs')
        samples.append((panel['pid'], query, previous))
    if len(samples) != 61 or sum(len(sample[1]) for sample in samples) != 2416:
        raise ValueError('Frozen panel changed')
    return samples


def references(samples, prior, rating):
    records = {}
    for dose in DOSES:
        records[dose] = np.full(len(prior), np.nan)
        for _, query, previous in samples:
            cal = previous[:dose]
            records[dose][query] = prior[query] + (rating[cal] - prior[cal]).sum() / (dose + 5)
    return records


def path_predictions(data, target, train, weights_train=None, intercept=False):
    valid = np.isfinite(data).all(axis=1)
    result = np.full((len(data), len(ALPHAS)), np.nan)
    result[valid, 0] = 0.
    for j, alpha in enumerate(ALPHAS[1:], 1):
        fit = Ridge(alpha=alpha, fit_intercept=intercept).fit(
            data[train], target[train], sample_weight=weights_train)
        result[valid, j] = fit.predict(data[valid])
    return result


def macro_inner(rows, query, baseline, corrections):
    losses = np.abs(rows.target.to_numpy()[query, None] -
                    (baseline[query, None] + corrections[query]).clip(1, 9))
    return pd.DataFrame(losses).groupby(rows.participant_id.iloc[query].to_numpy()).mean().mean()


def quality_features(blocks, fit):
    scaled = []
    for features, burden in blocks:
        limit = np.quantile(burden[fit], .9).clip(.01)
        reliability = np.minimum(1., limit / burden)
        scaled.append(scale_complete(features, fit) * reliability[:, None])
    return np.column_stack(scaled)


def train_panel(rows, samples, protocol, rest_blocks, task_blocks, keep, methods):
    rest = np.column_stack([features for features, _ in rest_blocks])
    task = np.column_stack([features for features, _ in task_blocks])
    model = {name: np.full(len(rows), np.nan) for name in methods}
    refs = {dose: np.full(len(rows), np.nan) for dose in DOSES}
    stimulus = np.full(len(rows), np.nan)
    tuning = []
    for fold in protocol['folds']:
        fit = rows.index[rows.participant_id.isin(fold['fit'])]
        prior, _ = stimulus_predictions(rows.iloc[fit], rows, target='target')
        base = references(samples, prior, rows.target.to_numpy())
        part = rows.participant_id
        outer = part.isin(fold['outer']).to_numpy()
        inner = part.isin(fold['inner']).to_numpy()
        eligible = keep[keep.isin(fit)]
        inner_q = keep[inner[keep] & np.isfinite(base[10][keep])]
        if len(eligible) == 0 or len(inner_q) == 0:
            raise ValueError('No matched training or inner query observations')
        stimulus[outer] = prior[outer]
        for dose in DOSES:
            refs[dose][outer] = base[dose][outer]
        target = grouped_training_target(rows, fit, fold['fold'])
        grouping = rows.loc[eligible, SESSION].copy()
        grouping['residual'] = target[eligible]
        averages = grouping.groupby(SESSION).residual.transform('mean').to_numpy()
        centered = target.copy()
        centered[eligible] -= averages
        means = target.copy()
        means[eligible] = averages
        session_rows = grouping.drop_duplicates(SESSION).index.to_numpy()
        r = scale_complete(rest, session_rows)
        t = scale_complete(task, eligible)
        r_path = path_predictions(r, means, session_rows, intercept=True)
        t_path = path_predictions(t, centered, eligible)
        paths = {'rest': r_path, 'task': t_path}
        if 'simple' in methods:
            full = np.column_stack((r, t))
            paths['simple'] = path_predictions(full, target, eligible, intercept=True)
            quality_rest = path_predictions(quality_features(rest_blocks, session_rows),
                                            means, session_rows, intercept=True)
            quality_task = path_predictions(quality_features(task_blocks, eligible),
                                            centered, eligible)
            for name, a, b in [('separate', r_path, t_path), ('weighted', quality_rest, quality_task)]:
                paths[name] = (a[:, :, None] + b[:, None, :]).reshape(len(rows), -1)
                paths[name + '_rest'] = a
                paths[name + '_task'] = b
        for name in methods:
            scores = macro_inner(rows, inner_q, base[10], paths[name])
            choice = int(scores.idxmin())
            model[name][outer] = paths[name][outer, choice]
            tuning.append(dict(fold=fold['fold'], model=name, choice=choice,
                               evaluation_rows=len(inner_q), fit_rows=len(eligible),
                               fit_sessions=len(session_rows), penalty=(
                                   [None if np.isinf(ALPHAS[k]) else ALPHAS[k]
                                    for k in divmod(choice, len(ALPHAS))]
                                   if name in ('separate', 'weighted') else
                                   (None if choice == 0 else ALPHAS[choice]))))
            if name in ('separate', 'weighted'):
                for level, col in zip(('rest', 'task'), divmod(choice, len(ALPHAS))):
                    model.setdefault(name + '_' + level, np.full(len(rows), np.nan))
                    model[name + '_' + level][outer] = paths[name + '_' + level][outer, col]
    return stimulus, refs, model, tuning


def summarize(rows, query, predictions, simultaneous=(), deltas=()):
    y = rows.target.to_numpy()[query]
    pids = rows.participant_id.to_numpy()[query]
    total = {}
    losses = {}
    for name, pred in predictions.items():
        p = pred[query].clip(1, 9)
        if not np.isfinite(p).all():
            raise ValueError(f'Incomplete matched predictions for {name}')
        error = y - p
        mae = pd.Series(abs(error)).groupby(pids).mean()
        rmse = pd.Series(error ** 2).groupby(pids).mean().pow(.5)
        ranks = [s_rho(y[pids == pid], p[pids == pid]) for pid in mae.index]
        finite = np.isfinite(ranks)
        losses[name] = mae.to_numpy()
        total[name] = dict(mae=float(mae.mean()), rmse=float(rmse.mean()),
                           pooled_rmse=float(np.sqrt(np.mean(error ** 2))),
                           within_id_spearman=float(np.nanmean(ranks)) if finite.any() else None,
                           spearman_ids=int(finite.sum()))
    draw = weights(len(np.unique(pids)))
    family = []
    for name in total:
        for ref in ('stimulus', 'ratings'):
            paired = losses[name] - losses[ref]
            total[name][ref] = dict(delta=float(paired.mean()), ci95=interval(paired, draw))
            if name in simultaneous:
                family.append((name, ref, paired))
    if family:
        columns = np.column_stack([x[2] for x in family])
        centered = draw @ columns - columns.mean(axis=0)
        sd = centered.std(axis=0).clip(1e-10)
        radius = np.quantile(np.max(abs(centered / sd), axis=1), .95) * sd
        for (name, ref, paired), bound in zip(family, radius):
            total[name][ref]['simultaneous_95'] = (paired.mean() + np.array([-bound, bound])).tolist()
    incremental = {}
    for model, base in deltas:
        paired = losses[model] - losses[base]
        incremental[f'{model} vs {base}'] = dict(delta=float(paired.mean()), ci95=interval(paired, draw))
    keys = rows.row_id.to_numpy()[query]
    digest = hashlib.sha256(','.join(map(str, sorted(keys))).encode()).hexdigest()
    return dict(participants=len(np.unique(pids)), queries=len(query), query_sha256=digest,
                models=total, incremental=incremental)


def controls(rows, query, baseline, models, fold_ids):
    groups = rows.loc[query].groupby(SESSION).groups
    rng = np.random.default_rng(95806)
    result = {}
    y = rows.target.to_numpy()
    r, t = models['rest'], models['task']
    observed, rest_null, task_null, records = [], [], [], []
    for ix in groups.values():
        ix = rows.loc[ix].sort_values('window_relative_start_s').index.to_numpy()
        target = y[ix]
        error = target - baseline[ix]
        rr, tt = r[ix], t[ix]
        observed.append(np.mean(abs(target - np.clip(baseline[ix] + rr + tt, 1, 9))))
        shifts = rng.integers(1, len(ix), size=999) if len(ix) > 1 else np.zeros(999, dtype=int)
        perm = (np.arange(len(ix))[None, :] + shifts[:, None]) % len(ix)
        task_null.append(abs(target - np.clip(baseline[ix] + rr + tt[perm], 1, 9)).mean(axis=1))
        records.append((float(error.mean()), float(rr.mean()), len(ix)))
    record = np.array(records)
    assignments = np.broadcast_to(np.arange(len(groups)), (999, len(groups))).copy()
    for fold in np.unique(fold_ids):
        pool = np.flatnonzero(fold_ids == fold)
        assignments[:, pool] = np.stack([rng.permutation(pool) for _ in assignments])
    for j, ix in enumerate(groups.values()):
        ix = np.asarray(ix)
        shift = assignments[:, j]
        rest_null.append(abs(y[ix] - np.clip(baseline[ix] + t[ix] +
                                             record[shift, 1, None], 1, 9)).mean(axis=1))
    mean = float(np.mean(observed))
    for label, null in [('within_session_shift', task_null), ('reassigned_rest', rest_null)]:
        distribution = np.mean(null, axis=0)
        result[label] = dict(observed=mean, null_median=float(np.median(distribution)),
                             p_lower=float((1 + (distribution <= mean).sum()) / 1000))
    residual = y[query] - baseline[query]
    session = pd.MultiIndex.from_frame(rows.loc[query, SESSION])
    centered = residual - pd.Series(residual, index=session).groupby(level=[0, 1]).transform('mean').to_numpy()
    rest_rho = s_rho(record[:, 0], record[:, 1])
    task_rho = s_rho(centered, t[query])
    result['components'] = dict(
        cross_session_baseline_mae=float(np.mean(abs(record[:, 0]))),
        cross_session_rest_mae=float(np.mean(abs(record[:, 0] - record[:, 1]))),
        cross_session_rest_rho=rest_rho if np.isfinite(rest_rho) else None,
        within_session_baseline_mae=float(np.mean(abs(centered))),
        within_session_task_mae=float(np.mean(abs(centered - t[query]))),
        within_session_task_rho=task_rho if np.isfinite(task_rho) else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('reports'))
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root
    phase5 = root / 'research_phase5'
    out = root / 'research_phase6'
    out.mkdir(exist_ok=True, mode=0o700)
    changes = phase5 / 'protocol/source_internal.csv'
    protocol_path = phase5 / 'protocol/frozen_internal.json'
    protocol = json.loads(protocol_path.read_text())
    if sha256(changes) != protocol['source_rows_sha256'] or sha256(SPLITS) != protocol['frozen_assignment_sha256']:
        raise ValueError('Frozen rows or assignments differ')
    rows = pd.read_csv(changes)
    assignment = pd.read_csv(SPLITS, usecols=['participant_id', 'split']).drop_duplicates()
    assignment = assignment[assignment.participant_id.isin(rows.participant_id)]
    if not assignment.participant_id.is_unique:
        raise ValueError('Frozen source participant has conflicting roles')
    assignment = assignment.set_index('participant_id')
    if not rows.participant_id.map(assignment.split).eq('train').all():
        raise ValueError('Unexpected participant role')
    all_outer = []
    for fold in protocol['folds']:
        groups = [set(fold[part]) for part in ('fit', 'inner', 'outer')]
        if len(set.union(*groups)) != len(set(rows.participant_id)) or sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError('Frozen fold overlap')
        all_outer.extend(fold['outer'])
    if len(all_outer) != len(set(all_outer)) or set(all_outer) != set(rows.participant_id):
        raise ValueError('Invalid outer fold routing')
    samples = protocol_samples(protocol, rows)
    primary = np.concatenate([episode[1] for episode in samples])
    extraction = root / 'research/crossday_private/full_extraction/event_features_internal.csv'
    rest, task, end = match_features(extraction, rows)
    cache = phase5 / 'cache'
    if not np.array_equal(np.load(cache / 'task_slots.npy'), rows.slot):
        raise ValueError('Task slots differ')
    task['eeg'] = np.load(cache / 'task_mean.npy').astype(float)
    sessions = pd.read_csv(cache / 'rest_sessions.csv').reset_index().set_index(SESSION)
    pos = sessions.loc[pd.MultiIndex.from_frame(rows[SESSION]), 'index'].to_numpy()
    rest['eeg'] = np.load(cache / 'rest_embeddings.npy')[pos].astype(float)
    rest_quality = np.load(cache / 'rest_quality.npy')[pos].mean(axis=1).clip(.01)
    task_quality = np.load(cache / 'task_quality.npy').mean(axis=1).clip(.01)
    history = {}
    for m in task:
        task[m], history[m] = past_inputs(task[m], rows, end)
    keep = {m: np.isfinite(rest[m]).all(axis=1) & np.isfinite(task[m]).all(axis=1) for m in task}
    if not keep['eeg'].all():
        raise ValueError('Incomplete primary EEG support')
    report = dict(coverage={}, controls={}, doses={}, matched={}, tuning={})
    for name in task:
        report['coverage'][name] = dict(rest=int(np.isfinite(rest[name][primary]).all(axis=1).sum()),
            task=int(np.isfinite(task[name][primary]).all(axis=1).sum()),
            matched=int(keep[name][primary].sum()), history=int((history[name][primary] > 0).sum()))
    # Load saved Phase 5 controls and use exactly the same per-participant episodes.
    frozen = rows.set_index('row_id')
    prior_models, _ = read_predictions(phase5, frozen, protocol)
    old_controls = ('rest/task', 'rest/quality', 'rest/rest_concat', 'crossday/past_session_norm',
                    'attribution/rest_only', 'attribution/causal_evoked', 'v1_refit/cdra')
    old = {name: data['correction'].mean(axis=1) for name, data in prior_models.items()
           if name in old_controls or name.startswith('v1_refit/')}
    with threadpool_limits(limits=2):
        uniform = np.ones(len(rows))
        rest_blocks = {m: (rest[m], rest_quality if m == 'eeg' else uniform) for m in rest}
        task_blocks = {m: (task[m], (1 + 1 / (1 + history[m])) *
                          (task_quality if m == 'eeg' else uniform)) for m in task}
        st, refs, models, tuning = train_panel(rows, samples, protocol, [rest_blocks['eeg']],
                                              [task_blocks['eeg']], rows.index, PRIMARY)
        if not np.allclose(st, next(iter(prior_models.values()))['prior'][:, 0]):
            raise ValueError('Stimulus reference differs from Phase 5')
        result5 = json.loads((phase5 / 'evaluation.json').read_text())
        previous = next(x for x in result5['results'] if (x['panel'], x['dose'], x['arm'],
                        x['method'], x['mode']) == ('day_1_2_k10', 10, 'previous', 'reference', 'ratings'))
        for dose in DOSES:
            base = refs[dose]
            pred = {'stimulus': st, 'ratings': base, **{m: base + models[m] for m in PRIMARY}}
            pred.update({name: base + x for name, x in old.items()})
            report['doses'][dose] = summarize(rows, primary, pred, PRIMARY if dose == 10 else ())
        matched = report['doses'][10]
        if (matched['query_sha256'] != previous['query_sha256'] or
                abs(matched['models']['ratings']['mae'] - previous['mae']) > 1e-10):
            raise ValueError('Frozen Phase 5 primary panel failed reproduction')
        report['tuning']['eeg'] = tuning
        fold_of = {pid: fold['fold'] for fold in protocol['folds'] for pid in fold['outer']}
        episodes = rows.loc[primary].groupby(SESSION).groups
        fold_ids = np.array([fold_of[pid] for pid, _ in episodes])
        report['controls'] = controls(rows, primary, refs[10], models, fold_ids)
        for panel, combinations in MATCHED.items():
            mods = ['eeg', 'resp'] if panel == 'respiration' else ['eeg', 'resp', 'gsr']
            eligible = rows.index[np.logical_and.reduce([keep[m] for m in mods])]
            query = primary[np.isin(primary, eligible)]
            variants = {'stimulus': st, 'ratings': refs[10]}
            for combination in combinations:
                ms = combination.split('+')
                _, base, prediction, tune = train_panel(
                    rows, samples, protocol, [rest_blocks[m] for m in ms],
                    [task_blocks[m] for m in ms], eligible, PRIMARY)
                for model in ('rest', 'task', 'simple', 'separate', 'weighted'):
                    variants[f'{combination}/{model}'] = base[10] + prediction[model]
                report['tuning'][f'{panel}/{combination}'] = tune
            pairs = [(f'{combination}/separate', f'{base}/separate') for combination, base in
                     [('eeg+resp', 'eeg'), ('eeg+resp', 'resp'), ('eeg+gsr', 'eeg'),
                      ('resp+gsr', 'resp'), ('eeg+resp+gsr', 'eeg+resp'),
                      ('eeg+resp+gsr', 'eeg+gsr'), ('eeg+resp+gsr', 'resp+gsr')]
                     if combination in combinations and base in combinations]
            report['matched'][panel] = summarize(rows, query, variants, deltas=pairs)
            matched_episodes = rows.loc[query].groupby(SESSION).groups
            matched_folds = np.array([fold_of[pid] for pid, _ in matched_episodes])
            report['matched'][panel]['controls'] = controls(
                rows, query, refs[10], prediction, matched_folds)
    report['inputs'] = {str(p): sha256(p) for p in (changes, protocol_path, SPLITS,
        extraction, cache / 'task_mean.npy', cache / 'task_slots.npy', cache / 'rest_embeddings.npy',
        cache / 'task_quality.npy', cache / 'rest_quality.npy', cache / 'rest_sessions.csv')}
    (out / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
