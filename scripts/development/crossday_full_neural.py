"""Train independent full-scale neural CDRA recipes or freeze and score the final system."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from crossday_design import PRIVATE, save_private
from crossday_full_design import MANIFEST, sha256
from crossday_full_linear import (Expert, allowed_labels, panels, rating_values,
                                   score, workload)
from crossday_neural import DEVICES, ResidualNet, inputs, tensors, train
from crossday_linear import STIM, source_residuals
from habs_crossday_baseline import paired_summary, stimulus_predictions

OUT = PRIVATE / 'full_neural'
LINEAR = PRIVATE / 'full_linear'
AUTH = PRIVATE / 'full_authorization_internal.json'


@dataclass
class NeuralExpert:
    embedding: pd.DataFrame
    population: pd.Series

    def features(self, frame):
        return self.embedding.loc[frame.index], self.population.loc[frame.index]


def project(snapshot, rows, device):
    raw = inputs(rows)
    model = ResidualNet(*(x.shape[1] for x in raw), snapshot['variant']).to(device)
    model.load_state_dict(snapshot['weights'])
    means = [(mean.numpy(), scale.numpy()) for mean, scale in snapshot['normalizers']]
    x = tensors(raw, (means, snapshot['gsr_fit'].numpy()), device)
    model.eval()
    with torch.no_grad():
        pred, embedding = model(*x)
    return NeuralExpert(pd.DataFrame(embedding.cpu().numpy(), index=rows.index),
                        pd.Series(pred.cpu().numpy(), index=rows.index))


def select_source(frame):
    train_rows = frame.loc[frame.participant_split.eq('train')].copy()
    complete = train_rows.groupby('participant_id').day.nunique()
    train_rows = train_rows.loc[train_rows.participant_id.isin(complete[complete.ge(2)].index)]
    if train_rows.participant_id.nunique() < 3:
        raise ValueError('Insufficient frozen training IDs')
    train_rows['rating_arousal'] = rating_values(train_rows.index)
    return train_rows


def fit_variant(variant, frame, manifest, inputs_hash, approval, linear_protocol, out):
    index = DEVICES[variant]
    if (approval.get('institutional_compute_authorized') is not True or
            index not in approval.get('gpu_indices', []) or
            approval.get('full_waveform_manifest_sha256') != inputs_hash['manifest_sha256']):
        raise ValueError('Compute authorization does not cover this GPU/manifest')
    device = torch.device('cuda', index)
    torch.cuda.set_device(device)
    folder = out / variant
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = folder / 'frozen.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['inputs'] != inputs_hash or previous['checkpoint_sha256'] != sha256(folder / 'model.pt'):
            raise ValueError('Frozen neural checkpoint does not match requested inputs')
        return

    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    source = select_source(frame)
    validation = panels(manifest, frame, 'validation')
    primary = [task.query for task in validation if task.name == 'day_1_2_k10']
    if not primary:
        raise ValueError('No independent Day 1 to Day 2 validation panel after QC')
    val = pd.concat(primary)
    labels = rating_values(allowed_labels(validation, same_day=True))
    stim, _ = stimulus_predictions(source, val[STIM])
    residual = source_residuals(source).to_numpy()
    train_data = inputs(source)
    arrays = [np.concatenate((x, y)) for x, y in zip(train_data, inputs(val), strict=True)]
    tr = np.arange(len(source))
    vi = np.arange(len(source), len(source) + len(val))
    choice = (vi, labels.loc[val.index].to_numpy() - stim, val.participant_id.to_numpy())
    best, _, _ = train(arrays, tr, residual, choice, variant, device, 30, 5, 2026)
    if best < 1:
        raise ValueError('Independent validation returned no finite early-stopping epoch')
    model, params = train(train_data, tr, residual, None, variant, device, best, 5, 2026, checkpoint=True)
    transforms, retained_gsr = params
    payload = dict(variant=variant, weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   normalizers=[(torch.tensor(mean), torch.tensor(scale)) for mean, scale in transforms],
                   gsr_fit=torch.tensor(retained_gsr))
    checkpoint = folder / 'model.pt'
    torch.save(payload, checkpoint)
    checkpoint.chmod(0o600)
    train_projection = project(payload, source, device)
    stim_train, _ = stimulus_predictions(source, source[STIM])
    baseline = np.abs(source.rating_arousal - stim_train)
    error = np.abs(source.rating_arousal - np.clip(stim_train + train_projection.population, 1, 9))
    save_private(folder / 'training.json', dict(
        fit_ids=int(source.participant_id.nunique()), fit_trials=len(source),
        in_sample_stimulus_macro_mae=float(baseline.groupby(source.participant_id).mean().mean()),
        in_sample_population_macro_mae=float(error.groupby(source.participant_id).mean().mean())))
    val_rows = frame.loc[frame.participant_split.eq('validation')]
    expert = project(payload, val_rows, device)
    alpha = linear_protocol['adaptation_alpha']
    if variant == 'adaptive':
        candidates = (10., 100.)
        tuning = [task for task in validation if task.name == 'day_1_2_k10']
        losses = {}
        for candidate in candidates:
            trial = score(source, {'rest': expert}, frame, tuning, labels, candidate, controls=False)
            endpoint = next(r for r in trial if r['dose'] == 10 and r['calibration'] == 'previous')
            losses[candidate] = next(v['macro_mae'] for v in endpoint['metrics'] if v['model'] == 'cdra_rest')
        alpha = min(candidates, key=lambda a: (losses[a], -a))
    validation_result = score(source, {'rest': expert}, frame, validation, labels, alpha=alpha)
    save_private(folder / 'validation.json', validation_result)
    save_private(marker, dict(inputs=inputs_hash, checkpoint_sha256=sha256(checkpoint), variant=variant,
                              gpu=index, selected_epochs=best, adaptation_alpha=alpha, bf16=torch.cuda.is_bf16_supported(),
                              train_ids=source.participant_id.nunique(), train_trials=len(source),
                              elapsed_seconds=perf_counter() - started,
                              peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                              selection='independent validation participant-macro residual MAE'))
    return validation_result


def final_test(manifest, frame, inputs_hash, approval, linear_protocol, linear, out):
    fingerprint = inputs_hash['manifest_sha256']
    if approval.get('full_waveform_manifest_sha256') != fingerprint or approval.get('test_after_freeze') is not True:
        raise ValueError('Final evaluation is not authorized for this frozen corpus')
    checkpoints, alphas = {}, {'linear': linear_protocol['adaptation_alpha']}
    for variant in DEVICES:
        folder = out / variant
        model = folder / 'model.pt'
        protocol = json.loads((folder / 'frozen.json').read_text())
        if protocol['inputs'] != inputs_hash or protocol['checkpoint_sha256'] != sha256(model):
            raise ValueError('Frozen neural snapshot or inputs changed')
        checkpoints[variant] = model
        alphas[variant] = protocol['adaptation_alpha']
    linear_ckpt = linear / 'linear.joblib'
    if linear_protocol['checkpoint_sha256'] != sha256(linear_ckpt):
        raise ValueError('Frozen linear snapshot changed')
    source_dir = Path(__file__).resolve().parent
    sources = ['crossday_full_linear.py', 'crossday_full_neural.py', 'crossday_linear.py',
               'crossday_neural.py', 'habs_crossday_baseline.py']
    protocol = dict(inputs=inputs_hash, checkpoints={k: sha256(v) for k, v in checkpoints.items()},
                    scoring_source_sha256={name: sha256(source_dir / name) for name in sources},
                    linear_checkpoint_sha256=sha256(linear_ckpt),
                    calibration_policy='first QC-eligible trials from previous sessions only; Day 1 and Day 2 pooled with equal total budget',
                    primary='Day 1 to Day 2 k=10 participant-macro MAE', adaptation_alphas=alphas)
    freeze = out / 'frozen_system.json'
    if freeze.exists():
        if json.loads(freeze.read_text()) != protocol:
            raise ValueError('The system differs from its recorded freeze')
    else:
        save_private(freeze, protocol)
    tasks = panels(manifest, frame, 'test')
    if not tasks:
        raise ValueError('No test panels survived signal quality checks')
    device = torch.device('cpu')
    test_rows = frame.loc[frame.participant_split.eq('test')]
    source, payload = joblib.load(linear_ckpt)
    experts = {'linear': {key: Expert(*spec) for key, spec in payload.items()}}
    for name, model in checkpoints.items():
        experts[name] = {'rest': project(torch.load(model, map_location='cpu', weights_only=True), test_rows, device)}
    from crossday_full_figures import render
    result_path = out / 'test.json'
    if result_path.exists():
        render(json.loads(result_path.read_text()), out, 'test')
        return
    started = out / 'test_started'
    if started.exists():
        if started.read_text().strip() != sha256(freeze):
            raise ValueError('Existing test run belongs to a different frozen protocol')
    else:
        with started.open('x') as lock:
            lock.write(sha256(freeze) + '\n')
    labels = rating_values(allowed_labels(tasks, same_day=False))
    result, paired = {}, {}
    for name, family in experts.items():
        by_id = {}
        result[name] = score(source, family, frame, tasks, labels, alpha=alphas[name],
                             same_day=False, paired_mae=by_id)
        paired[name] = by_id
    save_private(result_path, result)
    direct = []
    for key, reference in paired['linear'].items():
        linear_mae = reference['cdra_rest']
        for name in DEVICES:
            observed = paired[name][key]
            if not observed.index.equals(linear_mae.index):
                raise ValueError('Paired comparisons have different participating IDs')
            candidate = 'cdra_rest' if name == 'adaptive' else 'population_rest'
            direct.append(dict(panel=key[0], dose=key[1], calibration=key[2], family=name,
                               delta_vs_linear_cdra=paired_summary(observed[candidate] - linear_mae)))
            if name == 'adaptive':
                fusion = paired['fusion'][key]['ratings_population_rest']
                direct[-1]['delta_vs_conventional_neural_fusion_plus_ratings'] = paired_summary(
                    observed[candidate] - fusion)
    save_private(out / 'paired_neural_vs_linear.json', direct)
    render(result, out, 'test')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[*DEVICES, 'final'])
    parser.add_argument('--events', type=Path, default=PRIVATE / 'full_extraction/event_features_internal.csv')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--linear', type=Path, default=LINEAR)
    parser.add_argument('--authorization', type=Path, default=AUTH)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    manifest, frame = workload(args.events, args.manifest)
    inputs_hash = dict(manifest_sha256=sha256(args.manifest), features_sha256=sha256(args.events))
    line = json.loads((args.linear / 'frozen.json').read_text())
    if line['inputs'] != inputs_hash:
        parser.error('Full independent linear results must match the same event artifact')
    approval = json.loads(args.authorization.read_text())
    if args.stage == 'final':
        final_test(manifest, frame, inputs_hash, approval, line, args.linear, args.out)
    else:
        fit_variant(args.stage, frame, manifest, inputs_hash, approval, line, args.out)
        from crossday_full_figures import render
        render({args.stage: json.loads((args.out / args.stage / 'validation.json').read_text())},
               args.out / args.stage, 'validation')


if __name__ == '__main__':
    main()
