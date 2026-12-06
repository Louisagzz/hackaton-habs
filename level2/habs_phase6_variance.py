"""Estimate training-only participant, session, video and residual variance."""
import argparse
import json
import os
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared' / 'eda'))
from deep_stats import CrossedREML
from habs_phase6 import SESSION, grouped_training_target, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('reports'))
    args = parser.parse_args()
    os.umask(0o077)
    source = args.root / 'research_phase5/protocol'
    output = args.root / 'research_phase6'
    protocol = json.loads((source / 'frozen_internal.json').read_text())
    row_path = source / 'source_internal.csv'
    if sha256(row_path) != protocol['source_rows_sha256']:
        raise ValueError('Frozen source rows differ')
    rows = pd.read_csv(row_path)
    if set(rows.participant_split) != {'train'}:
        raise ValueError('Data outside frozen source scope')
    estimates = []
    for fold in protocol['folds']:
        index = rows.index[rows.participant_id.isin(fold['fit'])]
        fit = rows.loc[index].copy()
        fit['session'] = fit.groupby(SESSION).ngroup()
        design = CrossedREML(fit, ['participant_id', 'session', 'video'])
        actual = design.fit(fit.target)
        residual = design.fit(grouped_training_target(rows, index, fold['fold'])[index])
        if not (actual['converged'] and residual['converged']):
            raise RuntimeError(f"REML convergence failed for fold {fold['fold']}")
        estimates.append(dict(fold=fold['fold'], arousal=actual, rating_residual=residual))
    (output / 'variance.json').write_text(json.dumps(estimates, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
