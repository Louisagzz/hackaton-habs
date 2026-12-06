"""Matched alignment control on cached one-session Phase 3 features."""
from collections import Counter, defaultdict
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossday_design import ROOT, PRIVATE, distribution, join_ledger, load_annotations, save_private
from habs_crossday_baseline import measure, paired_summary, stimulus_predictions
from phase4a_models import matrix, PRIMARY_ALPHA

N_DRAWS = 200
K = 10
CORE = ('eeg', 'resp')
SPLIT = ROOT / 'reports/eda/splits_internal/participant.csv'
LABELS = ROOT / 'data/labels_train.csv'
LEDGER = ROOT / 'reports/eda/annotation_event_joins_internal.csv'
PILOT = ROOT / 'reports/phase3/trial_features_internal.csv'


def load():
    labels, ids = load_annotations(LABELS, SPLIT, 'split')
    labels['join_reason'] = join_ledger(labels, LEDGER, LABELS)
    source = labels.loc[labels.scorable & labels.join_reason.eq('matched_full')]
    waves = pd.read_csv(PILOT, low_memory=False)
    waves = waves.loc[waves.participant_id.isin(ids) & waves.split_participant.eq('train')].copy()
    match = source.set_index('row_id')
    waves = waves.loc[waves.eligible_arousal.eq(True) & waves.annotation_row_id.isin(match.index)]
    waves = waves.join(match[['video_theme', 'rating_arousal']], on='annotation_row_id', validate='one_to_one')
    keys = ['participant_id', 'day', 'start_marker', 'video']
    alignment = match.loc[waves.annotation_row_id, keys].reset_index(drop=True)
    for col in keys:
        if not waves[col].astype(str).reset_index(drop=True).eq(alignment[col].astype(str)).all():
            if col not in ('day', 'start_marker') or not np.array_equal(waves[col].astype(float), alignment[col]):
                raise ValueError('Phase 3 row identity differs from the frozen annotations')
    if not np.array_equal(waves.target_arousal, waves.rating_arousal):
        raise ValueError('Phase 3 targets differ from the frozen annotations')
    return source, waves


def panel(frame, modalities):
    flags = ['window_valid', 'rest_baseline_prevideo']
    for m in modalities:
        flags.extend(('available_' + m, 'rest_available_' + m))
    eligible = frame.loc[frame[flags].eq(True).all(axis=1)].copy()
    for normalized in (False, True):
        for modality in modalities:
            eligible = eligible[matrix(eligible, modalities=(modality,), normalized=normalized)
                                .notna().any(axis=1)]
    if eligible.duplicated(['participant_id', 'day', 'window_relative_start_s']).any():
        raise ValueError('Ambiguous sequence in cached pilot')
    if eligible.groupby('participant_id').day.nunique().gt(1).any():
        raise ValueError('The cached comparison assumes one session per pilot ID')
    return eligible


def fit_residual(source, fit, outer_pid, modalities, normalized):
    source = source[source.participant_id.ne(outer_pid)]
    residuals = pd.Series(index=fit.index, dtype=float)
    for inner_pid, inner in fit.groupby('participant_id'):
        pred, _ = stimulus_predictions(source[source.participant_id.ne(inner_pid)],
                                       inner[['video', 'video_theme']])
        residuals.loc[inner.index] = inner.rating_arousal.to_numpy() - pred
    transform = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
    x = transform.fit_transform(matrix(fit, modalities=modalities, normalized=normalized))
    model = Ridge(alpha=PRIMARY_ALPHA).fit(x, residuals)
    return transform, model


def predict_features(frame, transform, modalities, normalized):
    return transform.transform(matrix(frame, modalities=modalities, normalized=normalized))


def derangements(query, rng):
    """Reassign joint feature vectors inside consecutive blocks of 4–7 query trials."""
    blocks = np.array_split(np.arange(len(query)), max(1, len(query) // 4))
    if any(len(b) < 2 for b in blocks) or not query.video.is_unique:
        raise ValueError('Control requires distinct query videos and at least two donors')
    positions = np.empty((N_DRAWS, len(query)), dtype=int)
    for out in positions:
        for block in blocks:
            donor = rng.permutation(block)
            while np.any(donor == block):
                donor = rng.permutation(block)
            out[block] = donor
    return positions, [len(b) for b in blocks]


def summarize(rows, reference='stimulus'):
    records = []
    table = pd.DataFrame(rows)
    piv = table.pivot(index='pid', columns='model', values='mae')
    for name, frame in table.groupby('model', sort=False):
        records.append(dict(model=name, ids=len(frame), queries=int(frame.n.sum()),
                            participant_macro_mae=float(frame.mae.mean()),
                            pooled_mae=float(frame.error_sum.sum() / frame.n.sum()),
                            participant_mean_spearman=float(frame.rho.mean()) if frame.rho.notna().any() else None,
                            spearman_ids=int(frame.rho.notna().sum()),
                            paired_vs_stimulus=paired_summary(piv[name] - piv[reference])))
    return records


def experiment(source, waves, modalities, k, alignment_control):
    waves = panel(waves, modalities)
    rng = np.random.default_rng(2026)
    rows, control, lag, blocks = [], defaultdict(list), [], Counter()
    scored_cohorts = Counter()
    for pid, held in waves.groupby('participant_id'):
        held = held.sort_values('window_relative_start_s')
        cal, query = held.iloc[:k], held.iloc[k:]
        query = query[~query.video.isin(cal.video)].drop_duplicates('video', keep='first')
        if len(query) < 5:
            continue
        fit = waves[waves.participant_id.ne(pid)]
        fold_src = source[source.participant_id.ne(pid)]
        stim, _ = stimulus_predictions(fold_src, query[['video', 'video_theme']])
        base_cal, _ = stimulus_predictions(fold_src, cal[['video', 'video_theme']])
        offset = (cal.rating_arousal.to_numpy() - base_cal).sum() / (k + 5)
        predictions = {'stimulus': stim}
        if k:
            predictions['stimulus_plus_rating_prior'] = stim + offset
        if alignment_control:
            permutations, lengths = derangements(query, rng)
            blocks.update(lengths)
            onset = query.window_relative_start_s.to_numpy()
            lag.extend(np.abs(onset[permutations] - onset).ravel())
        y = query.rating_arousal.to_numpy()
        for normalized in (False, True):
            suffix = 'restnorm' if normalized else 'raw'
            tf, pop = fit_residual(source, fit, pid, modalities, normalized)
            x = predict_features(query, tf, modalities, normalized)
            effect = pop.predict(x)
            predictions['universal_' + suffix] = stim + effect
            if alignment_control:
                aligned = np.abs(y - np.clip(stim + effect, 1, 9)).mean()
                misaligned = np.abs(y - np.clip(stim + effect[permutations], 1, 9)).mean(axis=1)
                baseline = np.abs(y - np.clip(stim, 1, 9)).mean()
                control[suffix].append((aligned, misaligned, baseline))
            if k:
                predictions['universal_plus_rating_' + suffix] = stim + effect + offset
                xc = predict_features(cal, tf, modalities, normalized)
                calibration_residual = cal.rating_arousal.to_numpy() - base_cal - offset - pop.predict(xc)
                # Penalize coefficient movement toward zero change from the population model.
                center = xc.mean(axis=0)
                correction = Ridge(alpha=PRIMARY_ALPHA, fit_intercept=False).fit(
                    xc - center, calibration_residual - calibration_residual.mean())
                predictions['same_day_adapted_' + suffix] = stim + effect + offset + correction.predict(x - center)
        for name, values in predictions.items():
            n, error_sum, mae, rho = measure(y, values)
            rows.append(dict(pid=pid, model=name, n=n, error_sum=error_sum, mae=mae, rho=rho))
        scored_cohorts[str(query.cohort.iloc[0])] += 1
    result = dict(modalities=list(modalities), k=k, eligible_panel_rows=len(waves),
                  eligible_panel_ids=waves.participant_id.nunique(),
                  scored_ids_by_cohort=dict(scored_cohorts), results=summarize(rows))
    for suffix, records in control.items():
        aligned = np.array([r[0] for r in records])
        null = np.array([r[1] for r in records])
        baseline = np.array([r[2] for r in records])
        delta_draws = (null - baseline[:, None]).mean(axis=0)
        result.setdefault('alignment', {})[suffix] = dict(draws=N_DRAWS, block_size_histogram=dict(blocks),
            absolute_lag_seconds=distribution(np.asarray(lag).tolist()),
            aligned_macro_mae=float(aligned.mean()), stimulus_macro_mae=float(baseline.mean()),
            misaligned_mean_macro_mae=float(null.mean()),
            aligned_vs_stimulus=paired_summary(aligned - baseline),
            misaligned_mean_vs_stimulus=paired_summary(null.mean(axis=1) - baseline),
            aligned_vs_misaligned_mean=paired_summary(aligned - null.mean(axis=1)),
            misaligned_macro_delta_vs_stimulus_quantiles=np.quantile(delta_draws, [.025, .5, .975]).tolist(),
            misaligned_draws_macro_mae=null.mean(axis=0).tolist())
    return result


def main():
    os.umask(0o077)
    source, waves = load()
    joint = panel(waves, CORE + ('gsr',))
    result = dict(source='cached_phase3_single_session_only', ridge_alpha=PRIMARY_ALPHA,
                  window_seconds=[1, 9], rest_window_seconds=[5, 25],
                  cached_training_multiday_ids=int(waves.groupby('participant_id').day.nunique().gt(1).sum()),
                  alignment=experiment(source, waves, CORE, k=0, alignment_control=True),
                  same_day=experiment(source, waves, CORE, k=K, alignment_control=False),
                  gsr_core=experiment(source, joint, CORE, k=0, alignment_control=True),
                  gsr_fused=experiment(source, joint, CORE + ('gsr',), k=0, alignment_control=True))
    save_private(PRIVATE / 'pilot_alignment.json', result)
    for key in ('alignment', 'same_day', 'gsr_core', 'gsr_fused'):
        print(key, [(r['model'], round(r['participant_macro_mae'], 4)) for r in result[key]['results']])


if __name__ == '__main__':
    main()
