"""Render Phase 6 aggregate tables and figures from saved results."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from habs_phase5_finalize import interval_plot

LABELS = {'rest': 'Rest EEG', 'task': 'Evoked EEG', 'simple': 'Pooled ridge',
          'separate': 'Separate components', 'weighted': 'Quality-weighted components'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('reports/research_phase6'))
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root
    result = json.loads((root / 'results.json').read_text())
    doses = result['doses']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, reference in zip(axes, ('stimulus', 'ratings')):
        items = [doses['10']['models'][m][reference] for m in LABELS]
        interval_plot(ax, list(LABELS.values()), [r['delta'] for r in items],
                      [r['simultaneous_95'] for r in items],
                      'Participant-macro MAE difference', f'Compared with {reference} alone')
        ax.axvline(-.05, color='#9b673b', linestyle='--', linewidth=1)
    fig.savefig(root / 'primary_simultaneous_intervals.pdf')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    for key, label in [('stimulus', 'Stimulus'), ('ratings', 'Stimulus + ratings'),
                       ('rest', 'Stimulus + ratings + rest EEG'),
                       ('separate', 'Separate physiological corrections')]:
        ax.plot([int(dose) for dose in doses], [d['models'][key]['mae'] for d in doses.values()],
                marker='o', label=label, linewidth=1.5)
    ax.set_xticks(list(map(int, doses)))
    ax.set_xlabel('Previous-day calibration ratings')
    ax.set_ylabel('Participant-macro MAE')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='lower left', fontsize=8)
    fig.savefig(root / 'calibration_dose.pdf')
    plt.close(fig)
    rows = []
    panels = dict(eeg=doses['10'], **result['matched'])
    for name, panel in panels.items():
        for model, metrics in panel['models'].items():
            summary = dict(panel=name, model=model, participants=panel['participants'], queries=panel['queries'])
            for k, v in metrics.items():
                if isinstance(v, dict):
                    summary.update({f'{k}_{measure}': value for measure, value in v.items()})
                else:
                    summary[k] = v
            rows.append(summary)
    pd.DataFrame(rows).to_csv(root / 'aggregate_metrics.csv', index=False)


if __name__ == '__main__':
    main()
