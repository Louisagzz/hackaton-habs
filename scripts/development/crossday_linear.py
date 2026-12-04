"""Matched leave-one-ID-out linear experiments for the paired HABS corpus."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossday_design import PRIVATE, ROOT, build_tasks, join_ledger, load_annotations, load_inventory, save_private
from crossday_pilot_alignment import CORE, LEDGER, LABELS, SPLIT, derangements, summarize
from habs_crossday_baseline import measure, paired_summary, row_digest, stimulus_predictions
from phase4a_models import matrix, PRIMARY_ALPHA

FUSED = CORE + ('gsr',)
STIM = ['video', 'video_theme']


def load_panel(events, manifest_path, labels, splits, ledger):
    manifest = json.loads(manifest_path.read_text())
    extraction = json.loads(events.with_name('extraction_internal.json').read_text())
    if extraction['manifest_sha256'] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError('Feature extraction and cohort manifest do not agree')
    raw, ids = load_annotations(labels, splits, 'split')
    raw['join_reason'] = join_ledger(raw, ledger, labels)
    _, metadata, _ = load_inventory(labels.parent)
    planned = {(r['participant_id'], r['day']) for r in manifest['participants']}
    signal = pd.read_csv(events, low_memory=False)
    recorded = set(signal[['participant_id', 'day']].itertuples(index=False, name=None))
    if not recorded <= planned or any(pid not in ids for pid, _ in recorded):
        raise ValueError('Unexpected participant/session in feature table')
    if not signal.dataset_revision.eq(manifest['revision']).all() or not signal.event_uid.is_unique:
        raise ValueError('Invalid extracted event identity or revision')
    for pid, g in signal.groupby('participant_id'):
        if g.day.nunique() != 2:
            raise ValueError('Only complete training pairs may enter this experiment')
    index = pd.MultiIndex.from_frame(raw[['participant_id', 'day']])
    rows = raw.loc[index.isin(recorded)].copy()
    rows = rows.merge(signal.drop(columns='cohort'), on=['participant_id', 'day', 'start_marker', 'video'],
                      how='left', validate='one_to_one')
    process = rows.scorable & rows.join_reason.eq('matched_full')
    rows['order'] = rows.window_relative_start_s
    # Phase 3 independently checked the TAL start, end marker and window limits.
    raw['meta_onset'] = np.nan
    raw['metadata_event'] = -1
    for key, group in rows.groupby(['participant_id', 'day']):
        lookup = {(e[1], e[2]): (e[0], e[3]) for e in metadata[key].events}
        for r in group.itertuples():
            if (r.start_marker, r.video) in lookup:
                idx, onset = lookup[r.start_marker, r.video]
                raw.loc[raw.row_id.eq(r.row_id), ['meta_onset', 'metadata_event']] = [onset, idx]
    histories = raw.set_index('row_id')
    rows['meta_onset'] = rows.row_id.map(histories.meta_onset)
    rows['metadata_event'] = rows.row_id.map(histories.metadata_event)
    rows['order'] = rows.order.where(rows.window_valid.eq(True))
    ends = pd.read_csv(labels.parent / 'markers.csv').set_index('Start Marker')['End Marker']
    end_ok = rows.start_marker.map(ends).eq(rows.end_marker)
    matched = rows.loc[process]
    quality = dict(matched_labeled_candidates=len(matched),
                   missing_events=int(matched.event_uid.isna().sum()),
                   invalid_windows=int((matched.event_uid.notna() & ~matched.window_valid.eq(True)).sum()),
                   end_marker_mismatch=int((process & ~end_ok).sum()),
                   timing_reasons=dict(Counter(matched.timing_reason.fillna('unmatched'))),
                   quality_reasons=dict(Counter(matched.quality_reasons.fillna(''))))
    return rows.loc[process & end_ok & rows.order.notna()], raw, metadata, quality


def features(population, modalities, ks, history, metadata):
    eligible = population.rest_baseline_prevideo.eq(True)
    for m in modalities:
        eligible &= population['available_'+m].eq(True) & population['rest_available_'+m].eq(True)
    arrays = [matrix(population, modalities=modalities, normalized=norm) for norm in (False, True)]
    for values in arrays:
        eligible &= values.notna().any(axis=1)
    pop = population.loc[eligible].copy()
    duplicates = pop.duplicated(['participant_id', 'day', 'order'], keep=False)
    ambiguous = set(pop.loc[duplicates, ['participant_id', 'day']].itertuples(index=False, name=None))
    if ambiguous:
        idx = pd.MultiIndex.from_frame(pop[['participant_id', 'day']])
        pop = pop.loc[~idx.isin(ambiguous)]
    tasks, skips, _ = build_tasks(pop, history, metadata, ks, 5)
    tasks = [t for t in tasks if t.budget >= max(ks)]
    kept = pop.participant_id.isin({t.pid for t in tasks})
    pop = pop.loc[kept]
    return pop, tasks, [v.loc[pop.index] for v in arrays], skips


def source_residuals(fit):
    residuals = pd.Series(index=fit.index, dtype=float)
    for pid, inner in fit.groupby('participant_id'):
        source = fit[fit.participant_id.ne(pid)]
        pred, _ = stimulus_predictions(source, inner[STIM])
        residuals.loc[inner.index] = inner.rating_arousal.to_numpy() - pred
    return residuals


def physiology(x, fit, residuals):
    transform = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
    model = Ridge(alpha=PRIMARY_ALPHA).fit(transform.fit_transform(x.loc[fit.index]), residuals)
    x_scaled = pd.DataFrame(transform.transform(x), index=x.index)
    pop = pd.Series(model.predict(x_scaled.to_numpy()), index=x.index)
    return x_scaled, pop


def calibrated(cal, query, cal_stim, x, pop, alpha=PRIMARY_ALPHA):
    if cal.empty:
        return np.zeros(len(query))
    xc = x.loc[cal.index].to_numpy()
    center = xc.mean(axis=0)
    res = cal.rating_arousal.to_numpy() - cal_stim - pop.loc[cal.index]
    adjustment = Ridge(alpha=alpha, fit_intercept=False).fit(xc - center, res - res.mean())
    return adjustment.predict(x.loc[query.index].to_numpy() - center)


def evaluate(pop, tasks, arrays, ks, fusion=None):
    summary = {'ids': len(tasks), 'queries': sum(len(t.query) for t in tasks),
               'rows_in_source_panel': len(pop), 'query_row_sha256': row_digest([t.query for t in tasks]),
               'cohort_ids': dict(Counter(t.cohort for t in tasks))}
    if len(tasks) < 3:
        return dict(summary, status='fewer_than_three_complete_ids')
    rng = np.random.default_rng(2026)
    scores = {k: [] for k in ks}
    shuffle = {k: [] for k in ks}
    fallback_switches = Counter()
    for task in tasks:
        query = task.query
        fit = pop[pop.participant_id.ne(task.pid)]
        st, avg = stimulus_predictions(fit, query[STIM])
        earlier_preds, _ = stimulus_predictions(fit, task.earlier[STIM])
        later_preds, _ = stimulus_predictions(fit, task.fresh[STIM])
        residual = source_residuals(fit)
        phys_models = [physiology(x, fit, residual) for x in arrays]
        permutations, _ = derangements(query, rng)
        if fusion is not None:
            valid, x_full = fusion
            ffit = fit.loc[fit.index.intersection(x_full.index)]
            expert = (physiology(x_full, ffit, residual.loc[ffit.index])
                      if ffit.participant_id.nunique() >= 2 else None)
        for k in ks:
            earlier, later = task.earlier.iloc[:k], task.fresh.iloc[:k]
            b_prior = (earlier.rating_arousal.to_numpy() - earlier_preds[:k]).sum() / (k + 5)
            b_same = (later.rating_arousal.to_numpy() - later_preds[:k]).sum() / (k + 5)
            preds = {'global_mean': np.full(len(query), avg), 'stimulus': st,
                     'rating_prior_day': st + b_prior, 'rating_same_day': st + b_same}
            for suffix, (x, pop_effect) in zip(('raw', 'restnorm'), phys_models, strict=True):
                phys = pop_effect.loc[query.index].to_numpy()
                prior = calibrated(earlier, query, earlier_preds[:k], x, pop_effect)
                same = calibrated(later, query, later_preds[:k], x, pop_effect)
                preds['population_' + suffix] = st + phys
                preds['ratings_plus_population_' + suffix] = st + b_prior + phys
                preds['prior_adapted_' + suffix] = st + b_prior + phys + prior
                preds['same_day_adapted_' + suffix] = st + b_same + phys + same
            if fusion is not None:
                fallback = preds['prior_adapted_restnorm'].copy()
                mask = query.index.isin(valid)
                if expert is not None and mask.any() and earlier.index.isin(valid).all():
                    xc, fused_effect = expert
                    available = query.loc[mask]
                    delta = calibrated(earlier, available, earlier_preds[:k], xc, fused_effect)
                    fallback[mask] = st[mask] + b_prior + fused_effect.loc[available.index] + delta
                    fallback_switches[k] += int(mask.sum())
                preds['prior_adapted_restnorm_gsr_fallback'] = fallback
            y = query.rating_arousal.to_numpy()
            for name, values in preds.items():
                n, error_sum, mae, rho = measure(y, values)
                scores[k].append(dict(pid=task.pid, model=name, n=n, error_sum=error_sum, mae=mae, rho=rho))
            effect = phys + prior  # Rest-normalized joint effect from the last matched model.
            null = np.abs(y - np.clip(st + b_prior + effect[permutations], 1, 9)).mean(axis=1)
            shuffle[k].append((null, measure(y, preds['prior_adapted_restnorm'])[2]))
    result = dict(summary, status='executed', results={}, alignment={}, paired={})
    for k in ks:
        result['results'][str(k)] = summarize(scores[k])
        values = pd.DataFrame(scores[k]).pivot(index='pid', columns='model', values='mae')
        ref = values['prior_adapted_restnorm']
        result['paired'][str(k)] = {
            'prior_restnorm_vs_rating_prior': paired_summary(ref - values['rating_prior_day']),
            'prior_restnorm_vs_rating_plus_population': paired_summary(ref - values['ratings_plus_population_restnorm']),
            'prior_restnorm_vs_prior_raw': paired_summary(ref - values['prior_adapted_raw']),
            'same_day_vs_prior_restnorm': paired_summary(values['same_day_adapted_restnorm'] - ref),
        }
        if fusion is not None:
            result['paired'][str(k)]['gsr_fallback_vs_core'] = paired_summary(
                values['prior_adapted_restnorm_gsr_fallback'] - ref)
        null = np.array([d for d, _ in shuffle[k]])
        aligned = np.array([a for _, a in shuffle[k]])
        result['alignment'][str(k)] = dict(
            aligned_macro_mae=float(aligned.mean()), misaligned_mean_macro_mae=float(null.mean()),
            aligned_vs_misaligned=paired_summary(aligned - null.mean(axis=1)),
            misaligned_draws_macro_mae=null.mean(axis=0).tolist())
    if fusion is not None:
        result['fallback_query_counts'] = dict(fallback_switches)
    return result


def run(events, manifest, labels, splits, ledger, ks):
    rows, history, metadata, quality = load_panel(events, manifest, labels, splits, ledger)
    core, tasks, core_x, core_skips = features(rows, CORE, ks, history, metadata)
    gsr, joint_tasks, joint_x, gsr_skips = features(rows, FUSED, ks, history, metadata)
    # Fit fallback experts only on valid-GSR rows within the core source panel.
    full_x = matrix(core, modalities=FUSED, normalized=True)
    valid = (core.available_gsr.eq(True) & core.rest_available_gsr.eq(True) &
             matrix(core, modalities=('gsr',), normalized=True).notna().any(axis=1))
    valid_idx = core.index[valid]
    result = dict(doses=list(ks), ridge_alpha=PRIMARY_ALPHA, exclusions=quality,
                  core_task_exclusions=core_skips, gsr_task_exclusions=gsr_skips)
    result['core'] = evaluate(core, tasks, core_x, ks, (valid_idx, full_x.loc[valid_idx]))
    matched_core_x = [matrix(gsr, modalities=CORE, normalized=norm) for norm in (False, True)]
    result['valid_gsr_core'] = evaluate(gsr, joint_tasks, matched_core_x, ks)
    result['valid_gsr_fusion'] = evaluate(gsr, joint_tasks, joint_x, ks)
    if result['valid_gsr_core']['query_row_sha256'] != result['valid_gsr_fusion']['query_row_sha256']:
        raise ValueError('GSR ablations used different queries')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', type=Path, default=PRIVATE / 'extraction/event_features_internal.csv')
    parser.add_argument('--manifest', type=Path, default=PRIVATE / 'waveform_manifest_internal.json')
    parser.add_argument('--labels', type=Path, default=LABELS)
    parser.add_argument('--splits', type=Path, default=SPLIT)
    parser.add_argument('--ledger', type=Path, default=LEDGER)
    parser.add_argument('--out', type=Path, default=PRIVATE / 'paired_linear.json')
    parser.add_argument('--k', type=int, nargs='+', default=[0, 5, 10])
    args = parser.parse_args()
    if min(args.k) < 0:
        parser.error('Invalid negative calibration size')
    os.umask(0o077)
    result = run(args.events, args.manifest, args.labels, args.splits, args.ledger,
                 tuple(sorted(set(args.k))))
    result['inputs'] = dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                            event_features_sha256=hashlib.sha256(args.events.read_bytes()).hexdigest())
    save_private(args.out, result)
    if result['core']['status'] == 'executed':
        from crossday_figures import paired_models
        paired_models(result['core'])


if __name__ == '__main__':
    main()
