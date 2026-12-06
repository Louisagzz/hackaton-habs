"""Train published-architecture HABS regressors on the frozen development split."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from crossday_full_design import sha256


def eegnet(channels):
    """Temporal, depthwise spatial and separable temporal convolutions."""
    return nn.Sequential(
        nn.Conv2d(1, 8, (1, 64), padding='same', bias=False), nn.BatchNorm2d(8),
        nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False), nn.BatchNorm2d(16),
        nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(.25),
        nn.Conv2d(16, 16, (1, 16), padding='same', groups=16, bias=False),
        nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ELU(),
        nn.AvgPool2d((1, 8)), nn.Dropout(.25),
        nn.Flatten(), nn.Linear(16*32, 1),
    )


def deepconvnet(channels):
    """Four Deep4 temporal blocks with a full spatial filter in the first block."""
    layers = [nn.Conv2d(1, 25, (1, 10)), nn.Conv2d(25, 25, (channels, 1), bias=False)]
    for a, b in ((25, 25), (25, 50), (50, 100), (100, 200)):
        if a != b:
            layers.append(nn.Conv2d(a, b, (1, 10), bias=False))
        layers.extend([nn.BatchNorm2d(b), nn.ELU(), nn.MaxPool2d((1, 3)), nn.Dropout(.5)])
    layers.extend([nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(200, 1)])
    return nn.Sequential(*layers)


def transformer(dim, heads, depth, dropout):
    layer = nn.TransformerEncoderLayer(dim, heads, dim*4, dropout, activation='gelu',
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, nn.LayerNorm(dim), enable_nested_tensor=False)


class Conformer(nn.Module):
    """Local temporal-spatial patch embedding followed by global self-attention."""
    def __init__(self, channels):
        super().__init__()
        self.patch = nn.Sequential(nn.Conv2d(1, 40, (1, 25)),
                                   nn.Conv2d(40, 40, (channels, 1), bias=False),
                                   nn.BatchNorm2d(40), nn.ELU(), nn.AvgPool2d((1, 75), (1, 15)),
                                   nn.Dropout(.5), nn.Conv2d(40, 40, 1))
        self.encoder = transformer(40, 10, 6, .3)
        self.head = nn.Sequential(nn.LayerNorm(40), nn.Linear(40, 1))

    def forward(self, x):
        tokens = self.patch(x).squeeze(2).transpose(1, 2)
        return self.head(self.encoder(tokens).mean(dim=1))


class SpatialTemporal(nn.Module):
    """EEG-only TSMMF-inspired dual CNN token encoders with late fusion."""
    def __init__(self, channels):
        super().__init__()
        self.time_conv = nn.Sequential(nn.Conv2d(1, 16, (1, 25), padding='same'),
                                       nn.GELU(), nn.Conv2d(16, 64, (channels, 1)),
                                       nn.AvgPool2d((1, 32)))
        self.space_conv = nn.Sequential(nn.Conv2d(1, 64, (1, 25), stride=(1, 8)),
                                        nn.GELU(), nn.AdaptiveAvgPool2d((channels, 1)))
        self.time_encoder = transformer(64, 4, 2, .3)
        self.space_encoder = transformer(64, 4, 2, .3)
        self.time_tokens = nn.Parameter(torch.zeros(1, 33, 64))
        self.space_tokens = nn.Parameter(torch.zeros(1, channels + 1, 64))
        self.cls = nn.Parameter(torch.zeros(2, 1, 64))
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 1))

    def forward(self, x):
        time = self.time_conv(x).squeeze(2).transpose(1, 2)
        space = self.space_conv(x).squeeze(-1).transpose(1, 2)
        time = torch.cat((self.cls[:1].expand(len(x), -1, -1), time), dim=1)
        space = torch.cat((self.cls[1:].expand(len(x), -1, -1), space), dim=1)
        return self.head(torch.cat((self.time_encoder(time + self.time_tokens)[:, 0],
                                    self.space_encoder(space + self.space_tokens)[:, 0]), dim=1))


class SpectrumNet(nn.Module):
    """Compact temporal model on one-second DE and log power features."""
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.net = nn.Sequential(nn.Conv1d(channels * 10, 64, 3, padding=1), nn.BatchNorm1d(64),
                                 nn.ELU(), nn.Dropout(.3), nn.Conv1d(64, 32, 3, padding=1),
                                 nn.ELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1))

    def forward(self, x):
        x = x.squeeze(1).reshape(len(x), self.channels, 8, 10)
        return self.net(x.transpose(-1, -2).reshape(len(x), self.channels * 10, 8))


MODELS = {'eegnet': eegnet, 'deepconvnet': deepconvnet, 'conformer': Conformer,
          'tsmmf': SpatialTemporal, 'spectral': SpectrumNet}


def load_inputs(data, use_spectral, device):
    available = np.load(data / 'available.npy')
    rows = pd.read_csv(data / 'rows.csv')
    train = rows.participant_split.eq('train').to_numpy()
    x = np.load(data / ('spectral.npy' if use_spectral else 'wave.npy'), mmap_mode='r')
    if use_spectral:
        fit = np.where(available[train, :, None], x[train], np.nan)
        mean = np.nan_to_num(np.nanmean(fit, axis=0), nan=0.)
        scale = np.nan_to_num(np.nanstd(fit, axis=0), nan=1.).clip(.01)
    else:
        mean = np.zeros((x.shape[1], 1), dtype=np.float32)
        sum_sq = np.zeros(x.shape[1], dtype=np.float64)
        for idx in np.array_split(np.flatnonzero(train), 32):
            sum_sq += np.einsum('nct,nct->c', x[idx], x[idx], dtype=np.float64)
        denominator = available[train].sum(axis=0) * x.shape[-1]
        scale = np.sqrt(sum_sq / denominator.clip(1)).astype(np.float32)[:, None].clip(.01)
    normalized = torch.empty((len(rows), 1, *x.shape[1:]), dtype=torch.float32, device=device)
    for idx in np.array_split(np.arange(len(rows)), 32):
        batch = ((x[idx] - mean) / scale).clip(-8, 8)
        batch *= available[idx, :, None]
        normalized[idx] = torch.from_numpy(batch[:, None]).to(device)
    return rows, normalized, train, mean, scale


def gpu_info(index):
    output = subprocess.check_output(
        ['nvidia-smi', '-i', str(index), '--query-gpu=utilization.gpu,memory.used',
         '--format=csv,noheader,nounits'], text=True)
    util, mem = map(int, output.strip().split(','))
    return dict(utilization_percent=util, device_memory_mib=mem)


def fit(architecture, objective, data, target, device, gpu, epochs, patience, batch):
    folder = target / f'{architecture}_{objective}'
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / 'metrics.json').is_file():
        return
    clock = perf_counter()
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    torch.cuda.reset_peak_memory_stats(device)
    rows, x, train, mean, scale = load_inputs(data, architecture == 'spectral', device)
    panels = json.loads((data / 'panels.json').read_text())
    primary_ids = {i for p in panels if p['name'] == 'day_1_2_k10' for i in p['query']}
    valid = rows.row_id.isin(primary_ids).to_numpy()
    if (train & valid).any() or rows.loc[train, 'participant_id'].nunique() != 87:
        raise ValueError('Unexpected group assignment or missing trained participants')
    groups = rows.loc[valid, 'participant_id'].astype('category').cat.codes.to_numpy().astype('int64')
    group_ids = torch.from_numpy(groups.copy()).to(device)
    group_counts = group_ids.bincount()
    v_idx = torch.tensor(np.flatnonzero(valid), device=device)
    t_idx = torch.tensor(np.flatnonzero(train), device=device)
    y = torch.tensor(rows.target.to_numpy(), dtype=torch.float32, device=device)
    stim = torch.tensor(rows.stimulus.to_numpy(), dtype=torch.float32, device=device)
    label = rows.residual if objective == 'residual' else rows.target - 5.
    fit_y = torch.tensor(label.to_numpy(), dtype=torch.float32, device=device)
    offsets = stim if objective == 'residual' else torch.full_like(stim, 5.)
    model = MODELS[architecture](x.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=True)
    best, best_epoch, best_weights = np.inf, 0, None
    precision = torch.cuda.is_bf16_supported()

    def forward(index):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision):
            return model(x[index]).flatten().float()

    history = []
    for epoch in range(1, epochs+1):
        model.train()
        start = perf_counter()
        running = torch.zeros((), device=device)
        for index in t_idx[torch.randperm(len(t_idx), device=device)].split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(forward(index), fit_y[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            running += loss.detach() * len(index)
            if len(history) == 0 and not torch.isfinite(loss).item():
                raise ValueError('Nonfinite first-epoch training loss')
        measured_gpu = gpu_info(gpu)
        model.eval()
        with torch.inference_mode():
            val = torch.cat([forward(index) for index in v_idx.split(batch)])
            error = ((val + offsets[v_idx]).clamp(1., 9.) - y[v_idx]).abs()
            macro = (torch.zeros(len(group_counts), device=device)
                     .scatter_add_(0, group_ids, error) / group_counts).mean().item()
            pooled = error.mean().item()
        record = dict(epoch=epoch, train_huber=float(running.item()/len(t_idx)),
                      val_macro_mae=macro, val_pooled_mae=pooled,
                      epoch_s=round(perf_counter()-start, 3), **measured_gpu)
        history.append(record)
        print(json.dumps(dict(architecture=architecture, objective=objective, **record)), flush=True)
        if macro < best:
            best, best_epoch = macro, epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(dict(state_dict=best_weights, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                            architecture=architecture, objective=objective, epoch=epoch), folder / 'model.tmp')
            (folder / 'model.tmp').replace(folder / 'model.pt')
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        if epoch >= 9 and epoch - best_epoch >= patience:
            break
    if best_weights is None:
        raise ValueError('No finite validation checkpoint')
    model.load_state_dict(best_weights)
    model.eval()
    scored = rows.participant_split.eq('validation').to_numpy()
    idx = torch.tensor(np.flatnonzero(scored), device=device)
    with torch.inference_mode():
        prediction = torch.cat([forward(i) + offsets[i] for i in idx.split(batch)])
    pd.DataFrame(dict(row_id=rows.loc[scored, 'row_id'], prediction=prediction.cpu().numpy())).to_csv(
        folder / 'prediction.csv', index=False)
    result = dict(architecture=architecture, objective=objective, gpu=gpu,
                  device=torch.cuda.get_device_name(device), torch=torch.__version__, bf16=precision,
                  epochs=len(history), epoch_limit=epochs, batch_size=batch, patience=patience,
                  best_epoch=best_epoch, validation_macro_mae=best, train_trials=int(train.sum()),
                  validation_primary_ids=int(len(group_counts)), validation_primary_trials=int(valid.sum()),
                  input_shape=list(x.shape[1:]), parameters=sum(p.numel() for p in model.parameters()),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated(device)/2**20, 2),
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved(device)/2**20, 2),
                  epoch_gpu_utilization_pct=[item['utilization_percent'] for item in history],
                  elapsed_s=round(perf_counter()-clock, 2), checkpoint_sha256=sha256(folder/'model.pt'))
    pd.Series(result).to_json(folder / 'metrics.tmp', indent=2)
    (folder / 'metrics.tmp').replace(folder / 'metrics.json')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--models', choices=MODELS, nargs='+', required=True)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()
    os.umask(0o077)
    if not (args.data / 'complete.json').is_file():
        raise ValueError('Run the frozen development extraction first')
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    for model in args.models:
        for objective in ('direct', 'residual'):
            fit(model, objective, args.data, args.out, device, args.gpu, args.epochs, args.patience, args.batch)


if __name__ == '__main__':
    main()
