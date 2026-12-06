"""Compare HABS development baselines on identical queries and calibration rows."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossday_full_design import MANIFEST, sha256
from crossday_full_linear import Expert, predict, workload


def publish(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def references(data, output):
    import torch
    from crossday_full_neural import project
    from crossday_linear import STIM
    from habs_crossday_baseline import stimulus_predictions

    torch.set_num_threads(2)
    base = MANIFEST.parent
    _, rows = workload(data / 'events.csv', data / 'manifest.json')
    index = pd.read_csv(data / 'rows.csv').set_index('row_id')
    validation = rows.loc[rows.participant_split.eq('validation')].copy()
    validation['rating_arousal'] = index.target.reindex(validation.index)
    history, specs = joblib.load(base / 'full_linear/linear.joblib')
    stimulus, mean = stimulus_predictions(history, rows[STIM])
    if not np.allclose(stimulus, index.loc[rows.index, 'stimulus']) or not np.isclose(mean, index.global_mean.iloc[0]):
        raise ValueError('Frozen reference population differs from development training source')
    linear_frozen = json.loads((base / 'full_linear/frozen.json').read_text())
    neural_path = base / 'full_neural/adaptive'
    neural_frozen = json.loads((neural_path / 'frozen.json').read_text())
    neural_snapshot = neural_path/'model.pt'
    if sha256(neural_snapshot) != neural_frozen['checkpoint_sha256']:
        raise ValueError('Neural CDRA V1 snapshot checksum mismatch')
    if sha256(base / 'full_linear/linear.joblib') != linear_frozen['checkpoint_sha256']:
        raise ValueError('Linear CDRA V1 snapshot checksum mismatch')
    neural = project(torch.load(neural_snapshot, weights_only=True, map_location='cpu'),
                     validation, torch.device('cpu'))
    linear = {'rest': Expert(*specs['rest'])}
    records = []
    for panel in json.loads((data / 'panels.json').read_text()):
        query = validation.loc[panel['query']]
        for dose, arms in panel['calibration'].items():
            for arm, ids in arms.items():
                p, _ = predict(history, linear, validation, query, ids, linear_frozen['adaptation_alpha'])
                n, _ = predict(history, {'rest': neural}, validation, query, ids,
                               neural_frozen['adaptation_alpha'])
                for i, row in enumerate(panel['query']):
                    records.append(dict(panel=panel['name'], dose=int(dose), arm=arm, row_id=row,
                        global_mean=p['global_mean'][i], stimulus=p['stimulus'][i],
                        ratings_only=p['ratings_only'][i], population_v1=p['population_rest'][i],
                        ratings_population_v1=p['ratings_population_rest'][i],
                        cdra_linear_v1=p['cdra_rest'][i], cdra_neural_v1=n['cdra_rest'][i]))
    pd.DataFrame(records).to_csv(output/'references.tmp', index=False)
    (output/'references.tmp').replace(output/'references.csv')


def ridge(data, output):
    rows = pd.read_csv(data/'rows.csv')
    all_features = np.load(data/'spectral.npy')
    available = np.load(data/'available.npy')
    fit = rows.participant_split.eq('train').to_numpy()
    med = np.nan_to_num(np.nanmedian(np.where(available[fit, :, None], all_features[fit], np.nan), axis=0))
    all_features = np.where(available[:, :, None], all_features, med).reshape(len(rows), -1)
    if not np.isfinite(all_features).all():
        raise ValueError('Nonfinite spectral design')
    result = rows.loc[~fit, ['row_id']].copy()
    estimators = {}
    for objective, target, offset in [('direct', 'target', 0.), ('residual', 'residual', rows.loc[~fit, 'stimulus'])]:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1000., solver='lsqr', tol=0.0001))
        model.fit(all_features[fit], rows.loc[fit, target])
        result['ridge_spectral_'+objective] = model.predict(all_features[~fit]) + np.asarray(offset)
        estimators[objective] = model
    joblib.dump(dict(models=estimators, median=med, alpha=1000.), output/'ridge_spectral.joblib')
    result.to_csv(output/'ridge_spectral.tmp', index=False)
    (output/'ridge_spectral.tmp').replace(output/'ridge_spectral.csv')



def pooled_ridge(data, output):
    from sklearn.model_selection import GroupKFold
    from crossday_full_design import frozen_covariates
    from crossday_linear import source_residuals, STIM
    from habs_crossday_baseline import stimulus_predictions

    rows = pd.read_csv(data/'rows.csv')
    x = np.load(data/'spectral.npy', mmap_mode='r').reshape(len(rows), -1, 8, 10).mean(axis=2)
    x = x.reshape(len(rows), -1)
    fit = rows.participant_split.eq('train').to_numpy()
    # All channels passed QC on this matched cohort. Fail if that changes.
    if not np.load(data/'available.npy').all():
        raise ValueError('This reference assumes full EEG channel availability')
    groups = rows.loc[fit,'participant_id'].to_numpy()
    folds = list(GroupKFold(n_splits=4).split(x[fit],groups=groups))
    result = rows.loc[~fit, ['row_id']].copy()
    train_covariates = frozen_covariates().set_index('row_id').loc[rows.loc[fit,'row_id']].copy()
    train_covariates['rating_arousal'] = rows.loc[fit,'target'].to_numpy()
    residual_folds = []
    for training, valid in folds:
        inner = train_covariates.iloc[training]
        held = train_covariates.iloc[valid]
        stim, _ = stimulus_predictions(inner,held[STIM])
        residual_folds.append((source_residuals(inner).to_numpy(),held.rating_arousal.to_numpy()-stim))
    configs, metrics = {}, {}
    for objective,target,offset in [('direct','target',0.),('residual','residual',rows.loc[~fit,'stimulus'])]:
        x_fit,y_fit = x[fit],rows.loc[fit,target].to_numpy()
        candidates = (10.,100.,1000.,10000.)
        errors = []
        for alpha in candidates:
            for i,(training,valid) in enumerate(folds):
                model = make_pipeline(StandardScaler(),Ridge(alpha=alpha))
                tr_y, valid_y = residual_folds[i] if objective == 'residual' else (y_fit[training],y_fit[valid])
                model.fit(x_fit[training],tr_y)
                residual = np.abs(model.predict(x_fit[valid])-valid_y)
                for pid,error in pd.Series(residual).groupby(groups[valid]).mean().items():
                    errors.append(dict(alpha=alpha,fold=i,pid=pid,mae=float(error)))
        table = pd.DataFrame(errors)
        grouped = table.groupby('alpha').mae.mean()
        alpha = grouped.idxmin()
        model = make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x_fit,y_fit)
        result['ridge_pooled_'+objective] = model.predict(x[~fit])+np.asarray(offset)
        configs[objective] = model
        metrics[objective] = dict(alpha=alpha,inner_participant_macro_mae=grouped.to_dict())
    joblib.dump(configs,output/'ridge_pooled.joblib')
    publish(output/'ridge_pooled_selection.json',metrics)
    result.to_csv(output/'ridge_pooled.tmp',index=False)
    (output/'ridge_pooled.tmp').replace(output/'ridge_pooled.csv')


def paired_limits(delta, weights):
    # Each row of weights is an equally weighted participant bootstrap sample.
    averages = weights @ np.asarray(delta)
    return np.quantile(averages, [.025, .975]).tolist()



def diagnostics(reference, rows, by_participant, output):
    keys = ['panel','dose','arm']
    results = []
    for values, group in by_participant.groupby(keys, sort=True):
        pairs = [(m,m.removesuffix('_residual')+'_direct') for m in group
                 if m.endswith('_residual') and m.removesuffix('_residual')+'_direct' in group]
        pairs.extend((m,'spectral_residual') for m in ('eegnet_residual','deepconvnet_residual',
                     'conformer_residual','tsmmf_residual') if m in group and 'spectral_residual' in group)
        rng = np.random.default_rng(2026)
        weights = rng.multinomial(len(group),np.full(len(group),1./len(group)),size=4000)/len(group)
        for left,right in pairs:
            diff = group[left].to_numpy()-group[right].to_numpy()
            results.append(dict(zip(keys,values),model=left,reference=right,ids=len(group),
                                delta=float(diff.mean()),ci95=paired_limits(diff,weights)))
    calibration = []
    before = by_participant[by_participant.arm.eq('previous')].set_index(['panel','dose','pid'])
    current = by_participant[by_participant.arm.eq('same_day')].set_index(['panel','dose','pid'])
    if not before.index.equals(current.index):
        current = current.reindex(before.index)
    for key, diff in (before.drop(columns='arm')-current.drop(columns='arm')).groupby(level=[0,1],sort=True):
        if diff.isna().any().any():
            raise ValueError('Previous and same-day participants differ')
        rng = np.random.default_rng(2026)
        weights = rng.multinomial(len(diff),np.full(len(diff),1./len(diff)),size=4000)/len(diff)
        for model in diff:
            calibration.append(dict(panel=key[0],dose=key[1],model=model,ids=len(diff),
                                    previous_minus_same_day=float(diff[model].mean()),
                                    ci95=paired_limits(diff[model],weights)))
    selected = reference.loc[reference.panel.eq('day_1_2_k10') &
                             reference.dose.eq(10) & reference.arm.eq('previous')]
    aligned = []
    for model in [m for m in selected if m.endswith('_residual')]:
        rng = np.random.default_rng(2026)
        observed, shuffled = [], []
        for _, trial in selected.groupby(rows.loc[selected.row_id,'participant_id'].to_numpy()):
            trial = trial.assign(onset=rows.loc[trial.row_id,'window_relative_start_s'].to_numpy()).sort_values('onset')
            target = rows.loc[trial.row_id,'target'].to_numpy()
            prior = trial.ratings_only.to_numpy()
            eeg = (trial[model]-trial.stimulus).to_numpy()
            observed.append(np.abs(target-np.clip(prior+eeg,1.,9.)).mean())
            shift = rng.integers(1,len(trial),size=999)
            pseudo = eeg[(np.arange(len(trial))[None,:] + shift[:,None])%len(trial)]
            shuffled.append(np.abs(target-np.clip(prior[None,:]+pseudo,1.,9.)).mean(axis=1))
        null = np.mean(shuffled,axis=0)
        actual = float(np.mean(observed))
        aligned.append(dict(model=model,observed_macro_mae=actual,null_median_macro_mae=float(np.median(null)),
                            actual_minus_null_median=actual-float(np.median(null)),
                            exploratory_randomization_p=float((1+(null<=actual).sum())/(len(null)+1))))
    publish(output/'paired_diagnostics.json',dict(model_comparisons=results,
                                                  previous_minus_same_day=calibration,
                                                  primary_trial_alignment=aligned))


def score(data, output):
    rows = pd.read_csv(data/'rows.csv').set_index('row_id')
    reference = pd.read_csv(output/'references.csv')
    for baseline in ('ridge_spectral.csv','ridge_pooled.csv'):
        if (output/baseline).is_file():
            reference = reference.merge(pd.read_csv(output/baseline), on='row_id', validate='many_to_one')
    for path in sorted(output.glob('*/metrics.json')):
        table = pd.read_csv(path.parent/'prediction.csv').rename(columns={'prediction':path.parent.name})
        reference = reference.merge(table, on='row_id', validate='many_to_one')
    if reference.duplicated(['panel','dose','arm','row_id']).any():
        raise ValueError('Nonunique panel query rows')
    panels = json.loads((data/'panels.json').read_text())
    expected = defaultdict(set)
    for panel in panels:
        for key, arms in panel['calibration'].items():
            for arm in arms:
                expected[(panel['name'],int(key),arm)].update(panel['query'])
    models = list(reference.columns[4:])
    records, participant_mae = [], []
    for (name,dose,arm), frame in reference.groupby(['panel','dose','arm'], sort=True):
        if set(frame.row_id) != expected[(name,dose,arm)]:
            raise ValueError('Prediction merge changed the fixed panel')
        ordered = rows.loc[frame.row_id]
        y = ordered.target.to_numpy()
        if np.isnan(y).any():
            raise ValueError('Missing authorized validation targets')
        pred = frame[models].to_numpy()
        # For new population models, report the same shrinkage offset as the ratings-only reference.
        names = models.copy()
        for j, model in enumerate(models):
            if model.startswith(('eegnet_', 'deepconvnet_', 'conformer_', 'tsmmf_', 'spectral_', 'ridge_spectral_', 'ridge_pooled_')):
                names.append(model+'_ratings')
        offset = (frame.ratings_only-frame.stimulus).to_numpy()
        extra = [pred[:,j]+offset for j,m in enumerate(models) if m+'_ratings' in names]
        if extra:
            pred = np.column_stack([pred, *extra])
        error = np.abs(np.clip(pred,1.,9.) - y[:,None])
        by_id = pd.DataFrame(error, columns=names).groupby(ordered.participant_id.to_numpy()).mean()
        rng = np.random.default_rng(2026)
        weights = rng.multinomial(len(by_id), np.full(len(by_id),1./len(by_id)), size=4000)/len(by_id)
        stimulus, ratings = by_id.stimulus, by_id.ratings_only
        query_digest = hashlib.sha256(','.join(map(str,sorted(frame.row_id))).encode()).hexdigest()
        for j, model in enumerate(names):
            stim_delta = by_id[model] - stimulus
            rating_delta = by_id[model] - ratings
            record = dict(panel=name,dose=int(dose),arm=arm,model=model,ids=len(by_id),queries=len(frame),
                          query_sha256=query_digest,macro_mae=float(by_id[model].mean()),
                          pooled_mae=float(error[:,j].mean()),rmse=float(np.sqrt(np.mean(error[:,j]**2))),
                          delta_stim=float(stim_delta.mean()),ci_stim=paired_limits(stim_delta,weights),
                          delta_ratings=float(rating_delta.mean()),ci_ratings=paired_limits(rating_delta,weights))
            records.append(record)
        for pid, errors in by_id.iterrows():
            participant_mae.append(dict(panel=name,dose=int(dose),arm=arm,pid=pid,**errors.to_dict()))
    publish(output/'summary.json', records)
    pd.DataFrame(records).to_csv(output/'summary.csv',index=False)
    by_participant = pd.DataFrame(participant_mae)
    by_participant.to_csv(output/'participant_errors_internal.csv',index=False)
    diagnostics(reference, rows, by_participant, output)
    from habs_architecture_figures import render
    render(output, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['references','ridge','pooled','score'])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    {'references':references,'ridge':ridge,'pooled':pooled_ridge,'score':score}[args.stage](args.data,args.out)


if __name__ == '__main__':
    main()
