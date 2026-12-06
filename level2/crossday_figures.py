"""Render presentation figures from verified aggregate HABS results."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from crossday_design import PRIVATE, ROOT
from habs_crossday_baseline import B2, B3

OUT = ROOT / 'reports/research/figures'
BLUE = '#2563a2'
ORANGE = '#b65410'
GREY = '#64748b'


def load(name):
    return json.loads((PRIVATE / f'{name}.json').read_text())


def save(fig, name):
    fig.savefig(OUT / f'crossday_{name}.png', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def asymmetric(values, lows, highs):
    return np.maximum(np.array([np.subtract(values, lows), np.subtract(highs, values)]), 0)


def dose_response(panels):
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True, layout='constrained')
    for ax, (title, panel) in zip(axs, panels, strict=True):
        ax.axhline(0, color=GREY, linewidth=1)
        for name, color, label in [(B2, BLUE, 'Previous day'), (B3, ORANGE, 'Same day')]:
            rows = [r for r in panel['results'] if r['model'] == name]
            values = [r['paired_vs_stimulus']['delta_macro_mae'] for r in rows]
            lo, hi = zip(*(r['paired_vs_stimulus']['id_bootstrap_95pct'] for r in rows))
            ax.errorbar([r['k'] for r in rows], values, asymmetric(values, lo, hi),
                        color=color, label=label, marker='o', capsize=3, linewidth=1.8)
        ax.set_title(f"{title}\n{panel['query_ids']} IDs · {panel['query_trials']:,} fixed queries", loc='left')
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xlabel('Calibration ratings')
        ax.grid(axis='y', alpha=.18)
    axs[0].set_ylabel('Change in participant-macro MAE\nvs. stimulus alone')
    axs[1].legend(loc='lower left', frameon=False)
    fig.suptitle('Ratings-only calibration across recording days', fontsize=15, fontweight='bold')
    save(fig, 'dose_response')


def adaptation_timing(panels):
    fig, ax = plt.subplots(figsize=(8.4, 4), layout='constrained')
    ax.axvline(0, color=GREY, linewidth=1)
    for idx, (title, panel) in enumerate(panels):
        rows = [r for r in panel['same_day_vs_prior_day'] if r['k'] > 0]
        values = [r['delta_macro_mae'] for r in rows]
        lo, hi = zip(*(r['id_bootstrap_95pct'] for r in rows))
        ax.errorbar(values, np.arange(len(rows)) + (idx - .5) * .24, xerr=asymmetric(values, lo, hi),
                    color=[BLUE, ORANGE][idx], label=title, marker='o', linestyle='', capsize=3)
    ax.set_yticks(range(len(rows)), [f"k = {r['k']}" for r in rows])
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.18)
    ax.set_xlabel('Same-day MAE minus previous-day MAE\nNegative values favor same-day calibration')
    ax.set_title('Direct paired comparison of calibration days', loc='left', fontweight='bold')
    ax.legend(frameon=False, loc='lower right')
    save(fig, 'prior_vs_same_day')


def pilot_models(pilot):
    names = [
        ('stimulus', 'Stimulus only'), ('stimulus_plus_rating_prior', 'Stimulus + rating prior'),
        ('universal_raw', 'Stimulus + EEG/respiration'),
        ('universal_plus_rating_raw', 'Ratings + physiology'),
        ('universal_plus_rating_restnorm', 'Ratings + rest-normalized physiology'),
        ('same_day_adapted_restnorm', 'Same-day adaptation + rest normalization'),
    ]
    scores = {r['model']: r for r in pilot['same_day']['results']}
    values = [scores[k]['participant_macro_mae'] for k, _ in names]
    fig, ax = plt.subplots(figsize=(8.7, 4.1), layout='constrained')
    positions = np.arange(len(names))
    ax.scatter(values, positions, c=[GREY, BLUE, ORANGE, ORANGE, ORANGE, ORANGE], s=48, zorder=3)
    for x, y in zip(values, positions):
        ax.annotate(f'{x:.3f}', (x, y), xytext=(7, 0), textcoords='offset points', va='center')
    ax.axvline(values[0], color=GREY, linestyle=':', linewidth=1)
    ax.set_xlim(min(values) - .025, max(values) + .046)
    ax.set_yticks(positions, [label for _, label in names])
    ax.invert_yaxis()
    ax.set_xlabel('Participant-macro MAE')
    ax.set_title(f"Single-session pilot · {scores['stimulus']['ids']} IDs · {scores['stimulus']['queries']} matched queries\n"
                 '10 early ratings for calibration', loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=.18)
    save(fig, 'stimulus_rating_physiology')


def alignment(pilot):
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4), layout='constrained')
    specs = [(pilot['alignment'], 'EEG + respiration'),
             (pilot['gsr_fused'], 'EEG + respiration + GSR')]
    for ax, (panel, title) in zip(axs, specs, strict=True):
        values = panel['alignment']['raw']
        ax.hist(values['misaligned_draws_macro_mae'], bins=13, color='#d0dbea', label='Misaligned draws')
        ax.axvline(values['stimulus_macro_mae'], color=GREY, linestyle='--', linewidth=1.6, label='Stimulus only')
        ax.axvline(values['aligned_macro_mae'], color=BLUE, linewidth=2, label='Aligned physiology')
        ax.set_title(f"{title}\n{panel['eligible_panel_ids']} IDs · {panel['eligible_panel_rows']} queries", loc='left')
        ax.set_xlabel('Participant-macro MAE')
        ax.set_ylabel('Misalignment draws')
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Trial alignment controls in the cached pilot', fontsize=15, fontweight='bold')
    save(fig, 'alignment_control')


def paired_models(linear, neural=None):
    """Generate a figure only from a completed paired run on identical queries."""
    OUT.mkdir(parents=True, exist_ok=True)
    if neural is not None and neural['query_row_sha256'] != linear['query_row_sha256']:
        raise ValueError('Linear and neural figures require identical queries')
    doses = sorted(map(int, linear['results']))
    series = [(linear, 'stimulus', 'Stimulus', GREY),
              (linear, 'rating_prior_day', 'Stimulus + prior ratings', BLUE),
              (linear, 'ratings_plus_population_restnorm', 'Ratings + population physiology', '#518570'),
              (linear, 'prior_adapted_restnorm', 'Linear CDRA', ORANGE)]
    variant = neural['variant'] if neural is not None else 'linear'
    if neural is not None:
        series.append((neural, 'neural_plus_rating_prior', f'{variant.capitalize()} + prior ratings', '#6d4991'))
        if variant == 'adaptive':
            series.append((neural, 'neural_cdra_prior', 'Neural CDRA', '#ac3068'))
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout='constrained')
    for source, model, label, color in series:
        values = [next(row['participant_macro_mae'] for row in source['results'][str(k)]
                       if row['model'] == model) for k in doses]
        ax.plot(doses, values, marker='o', linewidth=1.7, label=label, color=color)
    ax.set_xticks(doses)
    ax.set_xlabel('Calibration ratings')
    ax.set_ylabel('Participant-macro MAE')
    ax.set_title(f"Paired cross-day models · {linear['ids']} IDs · {linear['queries']} matched queries",
                 loc='left', fontweight='bold')
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False)
    save(fig, f'paired_{variant}')


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
    panels = [('Metadata-matched', load('metadata_matched_k20')['primary']),
              ('Annotation coverage', load('annotation_only_k20')['primary'])]
    pilot = load('pilot_alignment')
    dose_response(panels)
    adaptation_timing(panels)
    pilot_models(pilot)
    alignment(pilot)


if __name__ == '__main__':
    main()
