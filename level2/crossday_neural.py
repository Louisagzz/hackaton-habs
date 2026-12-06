"""Small EEG temporal, fusion and personalized residual models for paired HABS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from crossday_design import PRIVATE, save_private
from crossday_linear import (CORE, LABELS, LEDGER, SPLIT, STIM, calibrated, features,
                             load_panel, source_residuals)
from crossday_pilot_alignment import summarize
from habs_crossday_baseline import measure, paired_summary, row_digest, stimulus_predictions
from baselines import columns_for
from signals import BANDS, ELECTRODES


DEVICES = {'eeg': 0, 'fusion': 1, 'adaptive': 2}
N_FRAMES = 8


class ResidualNet(nn.Module):
    def __init__(self, eeg_channels, resp_channels, gsr_channels, variant):
        super().__init__()
        self.fused = variant != 'eeg'
        self.eeg = nn.Sequential(nn.Conv1d(eeg_channels * 2, 32, 3, padding=1),
                                 nn.GroupNorm(4, 32), nn.GELU(),
                                 nn.Conv1d(32, 16, 3, padding=1), nn.GELU())
        if self.fused:
            self.resp = nn.Sequential(nn.Linear(resp_channels, 8), nn.GELU())
            self.gsr = nn.Sequential(nn.Linear(gsr_channels, 8), nn.GELU())
        self.embedding = nn.Sequential(nn.Linear(32 + (16 if self.fused else 0), 16), nn.Tanh())
        self.head = nn.Linear(16, 1)

    def forward(self, eeg, eeg_mask, resp, gsr, gsr_mask):
        z = self.eeg(torch.cat([eeg, eeg_mask], dim=1))
        pieces = [z.mean(dim=-1), z.amax(dim=-1)]
        if self.fused:
            pieces.extend([self.resp(resp), self.gsr(gsr) * gsr_mask])
        embedding = self.embedding(torch.cat(pieces, dim=1))
        return self.head(embedding).squeeze(-1), embedding


def inputs(pop):
    cols = [f'norm__temporal_eeg__{channel}__{band}__{frame}'
            for channel in ELECTRODES for band in BANDS for frame in range(N_FRAMES)]
    present = pop.reindex(columns=cols).to_numpy(np.float32)
    if not np.isfinite(present).any(axis=1).all():
        raise ValueError('Temporal EEG missing on linear comparison rows; rerun paired extraction')
    eeg = present.reshape(len(pop), -1, N_FRAMES)
    resp = pop.reindex(columns=columns_for(['resp'], True)).to_numpy(np.float32)
    gsr = pop.reindex(columns=columns_for(['gsr'], True)).to_numpy(np.float32)
    valid = (pop.available_gsr.eq(True) & pop.rest_available_gsr.eq(True)).to_numpy()
    return eeg, resp, np.where(valid[:, None], gsr, np.nan)


def scale_params(x, idx):
    """Estimate feature scales on the source fold only."""
    fit = x[idx]
    valid = np.isfinite(fit)
    count = np.maximum(valid.sum(axis=0), 1)
    finite = np.where(valid, fit, 0)
    mean = finite.sum(axis=0) / count
    scale = np.sqrt(np.where(valid, (finite - mean)**2, 0).sum(axis=0) / count)
    scale = np.where(scale > 1e-6, scale, 1)
    return mean, scale


def preprocessing(data, idx):
    eeg, resp, gsr = data
    gsr_fit = np.isfinite(gsr[idx]).any(axis=0)
    return [scale_params(array, idx) for array in (eeg, resp, gsr)], gsr_fit


def tensors(data, params, device):
    eeg, resp, gsr = data
    normalizers, gsr_fit = params
    gsr = np.where(gsr_fit, gsr, np.nan)
    scaled = [np.where(np.isfinite(x), (x - mean) / scale, 0).clip(-10, 10).astype(np.float32)
              for x, (mean, scale) in zip((eeg, resp, gsr), normalizers, strict=True)]
    values = (scaled[0], np.isfinite(eeg).astype(np.float32), scaled[1], scaled[2],
              np.isfinite(gsr).any(axis=1, keepdims=True).astype(np.float32))
    return [torch.as_tensor(v, device=device) for v in values]


def train(data, fit_idx, fit_y, validation, variant, device, epochs, patience, seed, checkpoint=False):
    torch.manual_seed(seed)
    params = preprocessing(data, fit_idx)
    x = tensors(data, params, device)
    model = ResidualNet(data[0].shape[1], data[1].shape[1], data[2].shape[1], variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    fit_index = torch.tensor(fit_idx, dtype=torch.long, device=device)
    fit_x = [z.index_select(0, fit_index) for z in x]
    target = torch.tensor(fit_y, dtype=torch.float32, device=device)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if validation is not None:
        val_idx, val_y, val_groups = validation
        val_index = torch.tensor(val_idx, dtype=torch.long, device=device)
        val_x = [z.index_select(0, val_index) for z in x]
        group_idx = [torch.as_tensor(np.flatnonzero(val_groups == g), device=device)
                     for g in np.unique(val_groups)]
        val_y = torch.as_tensor(val_y, dtype=torch.float32, device=device)
    best, best_epoch = float('inf'), 0
    generator = torch.Generator(device=device).manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(fit_idx), generator=generator, device=device).split(64):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                pred, _ = model(*(z[batch] for z in fit_x))
                loss = F.smooth_l1_loss(pred.float(), target[batch])
            loss.backward()
            opt.step()
        if validation is None:
            continue
        with torch.no_grad():
            model.eval()
            pred, _ = model(*val_x)
            errors = (pred - val_y).abs()
            score = float(torch.stack([errors[g].mean() for g in group_idx]).mean())
        if score < best - 1e-4:
            best, best_epoch = score, epoch
        elif epoch - best_epoch >= patience:
            break
    if validation is not None:
        return best_epoch, None, None
    model.eval()
    if checkpoint:
        return model, params
    with torch.no_grad():
        pred, embedding = model(*x)
    return epochs, pred.cpu().numpy(), embedding.cpu().numpy()


def evaluate(pop, tasks, doses, variant, device, epochs=30, patience=5):
    if len(tasks) < 4:
        return dict(status='fewer_than_four_complete_ids', ids=len(tasks))
    data = inputs(pop)
    pos = pd.Series(np.arange(len(pop)), index=pop.index)
    doses = tuple(doses)
    scores = {k: [] for k in doses}
    selected_epochs = []
    started = perf_counter()
    for fold, task in enumerate(tasks):
        source = pop[pop.participant_id.ne(task.pid)]
        # An inner participant group picks stopping epochs. Refit on the entire
        # outer source panel at that fixed epoch count for the matched comparison.
        inner_ids = sorted(source.participant_id.unique(),
                           key=lambda pid: hashlib.sha256(f'cdra-inner:{task.pid}:{pid}'.encode()).digest())
        val = source[source.participant_id.isin(inner_ids[:max(1, len(inner_ids) // 5)])]
        inner = source.loc[~source.index.isin(val.index)]
        val_stim, _ = stimulus_predictions(inner, val[STIM])
        val_y = val.rating_arousal.to_numpy() - val_stim
        seed = 2026 + fold
        n_epochs, _, _ = train(data, pos.loc[inner.index].to_numpy(),
                               source_residuals(inner).to_numpy(),
                               (pos.loc[val.index].to_numpy(), val_y, val.participant_id.to_numpy()),
                               variant, device, epochs, patience, seed)
        if n_epochs < 1:
            raise ValueError('Inner validation did not yield finite early-stopping scores')
        _, pop_y, embedding = train(data, pos.loc[source.index].to_numpy(),
                                    source_residuals(source).to_numpy(), None, variant, device,
                                    n_epochs, patience, seed)
        selected_epochs.append(n_epochs)
        pop_effect = pd.Series(pop_y, index=pop.index)
        x = pd.DataFrame(embedding, index=pop.index)
        query = task.query
        st, _ = stimulus_predictions(source, query[STIM])
        effect = pop_effect.loc[query.index].to_numpy()
        y = query.rating_arousal.to_numpy()
        for k in doses:
            predictions = {'stimulus': st, 'neural_population': st + effect}
            for label, calibration in [('prior', task.earlier), ('same', task.fresh)]:
                cal = calibration.iloc[:k]
                stim_cal, _ = stimulus_predictions(source, cal[STIM])
                offset = (cal.rating_arousal.to_numpy() - stim_cal).sum() / (k + 5)
                predictions['rating_' + label] = st + offset
                predictions['neural_plus_rating_' + label] = st + effect + offset
                if variant == 'adaptive':
                    adjustment = calibrated(cal, query, stim_cal, x, pop_effect)
                    predictions['neural_cdra_' + label] = st + effect + offset + adjustment
            for name, predicted in predictions.items():
                n, error, mae, rho = measure(y, predicted)
                scores[k].append(dict(pid=task.pid, model=name, n=n, error_sum=error, mae=mae, rho=rho))
    paired = {}
    for k in doses:
        table = pd.DataFrame(scores[k]).pivot(index='pid', columns='model', values='mae')
        paired[str(k)] = paired_summary(table['neural_plus_rating_same'] - table['neural_plus_rating_prior'])
        if variant == 'adaptive':
            paired[str(k)] = dict(neural_plus_rating=paired[str(k)],
                                  neural_cdra=paired_summary(table['neural_cdra_same'] - table['neural_cdra_prior']),
                                  neural_cdra_vs_rating=paired_summary(table['neural_cdra_prior'] - table['rating_prior']))
    return dict(status='executed', variant=variant, ids=len(tasks), queries=sum(len(t.query) for t in tasks),
                query_row_sha256=row_digest([t.query for t in tasks]), elapsed_seconds=perf_counter()-started,
                selected_epochs=selected_epochs, device=str(device),
                bf16=device.type == 'cuda' and torch.cuda.is_bf16_supported(),
                results={str(k): summarize(scores[k]) for k in doses}, same_day_vs_prior=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=DEVICES, required=True)
    parser.add_argument('--manifest', type=Path, default=PRIVATE / 'waveform_manifest_internal.json')
    parser.add_argument('--events', type=Path, default=PRIVATE / 'extraction/event_features_internal.csv')
    parser.add_argument('--linear', type=Path, default=PRIVATE / 'paired_linear.json')
    parser.add_argument('--gpu-authorization', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--k', type=int, nargs='+', default=(0, 5, 10))
    args = parser.parse_args()
    os.umask(0o077)
    doses = tuple(sorted(set(args.k)))
    if min(doses) < 0:
        parser.error('Calibration sizes must be nonnegative')
    device = torch.device(args.device)
    if device.type != 'cpu':
        expected = DEVICES[args.variant]
        if device.type != 'cuda' or device.index != expected or args.gpu_authorization is None:
            parser.error(f'{args.variant} requires approved cuda:{expected}')
        approved = json.loads(args.gpu_authorization.read_text())
        manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        if (approved.get('institutional_compute_authorized') is not True or
                expected not in approved.get('gpu_indices', []) or
                approved.get('manifest_sha256') != manifest_hash):
            parser.error('Compute authorization does not match device and paired corpus')
    linear = json.loads(args.linear.read_text())
    if linear['core']['status'] != 'executed' or tuple(linear['doses']) != doses:
        parser.error('Matched linear results must exist with the same doses')
    fingerprints = dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        event_features_sha256=hashlib.sha256(args.events.read_bytes()).hexdigest())
    if linear.get('inputs') != fingerprints:
        parser.error('Linear results must come from the same manifest and feature artifact')
    rows, history, metadata, _ = load_panel(args.events, args.manifest, LABELS, SPLIT, LEDGER)
    pop, tasks, _, _ = features(rows, CORE, doses, history, metadata)
    if row_digest([t.query for t in tasks]) != linear['core']['query_row_sha256']:
        parser.error('Neural and linear query panels differ')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    result = evaluate(pop, tasks, doses, args.variant, device)
    result['inputs'] = fingerprints
    save_private(PRIVATE / f'paired_neural_{args.variant}.json', result)
    if result['status'] == 'executed':
        from crossday_figures import paired_models
        paired_models(linear['core'], neural=result)


if __name__ == '__main__':
    main()
