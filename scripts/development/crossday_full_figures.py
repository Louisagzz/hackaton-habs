"""Figures and a brief result summary for completed independent CDRA runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


FOCAL = {'linear': 'cdra_rest', 'adaptive': 'cdra_rest', 'eeg': 'population_rest',
         'fusion': 'population_rest'}


def get(rows, panel='day_1_2_k10', dose=10):
    return next((r for r in rows if (r['panel'], r['dose'], r['calibration']) ==
                 (panel, dose, 'previous')), None)


def model(record, name):
    return next(m for m in record['metrics'] if m['model'] == name)


def plot(out, name, title, values):
    if not values:
        return
    fig, ax = plt.subplots(figsize=(9, max(3.6, .38*len(values)+1.6)), layout='constrained')
    labels, rates = zip(*values)
    ax.scatter(rates, range(len(labels)), color='#225c9c', s=36, zorder=3)
    for i, value in enumerate(rates):
        ax.annotate(f'{value:.3f}', (value, i), xytext=(6, 0), textcoords='offset points', va='center')
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.margins(x=.17)
    ax.set_xlabel('Participant-macro MAE')
    ax.set_title(title, loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=.2)
    fig.savefig(out / f'{name}.png', dpi=200)
    plt.close(fig)


def render(families, out, role):
    out = Path(out)
    rows = {k: r for k, v in families.items() if (r := get(v)) is not None}
    if not rows:
        return
    example = next(iter(rows.values()))
    identity = (example['query_row_sha256'], example['ids'], example['queries'])
    if any((r['query_row_sha256'], r['ids'], r['queries']) != identity for r in rows.values()):
        raise ValueError('Primary comparison scored different query identities')
    label = f"{role.capitalize()} · {identity[1]} IDs · {identity[2]} Day 1 to Day 2 queries · k=10"
    common = [('Global mean', model(example, 'global_mean')['macro_mae']),
              ('Stimulus and theme', model(example, 'stimulus')['macro_mae']),
              ('Stimulus + previous ratings', model(example, 'ratings_only')['macro_mae'])]
    if 'linear' in rows:
        common.append(('Population physiology', model(rows['linear'], 'population_rest')['macro_mae']))
    common.extend(({'linear':'Linear CDRA', 'adaptive':'Neural CDRA', 'fusion':'Neural fusion', 'eeg':'Neural EEG'}[k],
                   model(v, FOCAL[k])['macro_mae']) for k,v in rows.items())
    plot(out, 'baseline_comparison_' + role, label, common)
    focus = 'adaptive' if 'adaptive' in rows else next(iter(rows))
    if 'linear' in rows:
        linear = rows['linear']
        names = [('Rest-normalized CDRA', 'cdra_rest'), ('Raw CDRA', 'cdra_raw'),
                 ('Population physiology + ratings', 'ratings_population_rest'),
                 ('Without EEG', 'cdra_resp'), ('Without respiration', 'cdra_eeg')]
        plot(out, 'modality_ablation_' + role, 'Linear modality ablations · ' + label, [(display, model(linear, m)['macro_mae']) for display, m in names])
        gsr = linear.get('gsr_matched')
        if gsr:
            plot(out, 'gsr_ablation_' + role,
                 f"{role.capitalize()} valid GSR · {gsr['ids']} IDs · {gsr['queries']} matched queries",
                 [('EEG and respiration', gsr['core_macro_mae']),
                  ('EEG, respiration and GSR', gsr['fused_macro_mae'])])
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    chosen = 'day_1_2_k20' if get(families[focus], 'day_1_2_k20', 20) else 'day_1_2_k10'
    for variant, values in families.items():
        points = [(r['dose'], model(r, FOCAL[variant])['macro_mae']) for r in values
                  if r['panel'] == chosen and r['calibration'] == 'previous']
        if points:
            x, y = zip(*sorted(points))
            ax.plot(x, y, 'o-', label=variant)
    ax.set_xlabel('Calibration ratings')
    ax.set_ylabel('Participant-macro MAE')
    ax.set_title(f'{role.capitalize()} calibration dose-response', loc='left', fontweight='bold')
    ax.legend(frameon=False)
    fig.savefig(out / f'calibration_dose_response_{role}.png', dpi=200)
    plt.close(fig)
    days = []
    for r in families[focus]:
        if r['dose'] != 10 or r['calibration'] not in ('previous', 'pooled_days'):
            continue
        if r['panel'] in ('day_1_2_k10', 'day_3_k10', 'day_1_3_k10', 'day_2_3_k10'):
            days.append((f"{r['panel'].removesuffix('_k10').replace('_',' ')} · {r['calibration']} · {r['ids']} IDs",
                         model(r, FOCAL[focus])['macro_mae']))
    plot(out, 'crossday_generalization_' + role, f'{role.capitalize()} cross-day performance · k=10', days)
    if 'alignment' in rows[focus]:
        entry = rows[focus]
        fig, ax = plt.subplots(figsize=(7.2, 4), layout='constrained')
        ax.hist(entry['alignment']['misaligned_draws_macro_mae'], color='#c2d3e9', bins=14, label='Misaligned')
        ax.axvline(model(entry, 'cdra_rest')['macro_mae'], color='#285584', label='Aligned CDRA')
        ax.axvline(model(entry, 'ratings_only')['macro_mae'], color='#b05d1a', label='Ratings only')
        ax.set_title(label, loc='left')
        ax.set_xlabel('Participant-macro MAE')
        ax.set_ylabel('Misalignment draws')
        ax.legend(frameon=False)
        fig.savefig(out / f'alignment_control_{role}.png', dpi=200)
        plt.close(fig)
    if role == 'test':
        lines = ['# Independent HABS results', '', label, '', '| Model | Macro MAE |', '|---|---:|']
        lines.extend(f'| {key} | {value:.4f} |' for key, value in common)
        lines.append('')
        for kind in ('linear', 'adaptive'):
            if kind not in rows:
                continue
            record = rows[kind]
            for ref, stats in [('stimulus', model(record, 'cdra_rest')['paired_vs_stimulus']),
                               ('ratings-only', record['cdra_vs_ratings']),
                               ('ratings + population physiology', record['cdra_vs_population_residual'])]:
                lo, hi = stats.get('id_bootstrap_95pct', (None, None))
                interval = f' [{lo:+.4f}, {hi:+.4f}]' if lo is not None else ''
                lines.append(f"- {kind.capitalize()} CDRA versus {ref} changed MAE by {stats['delta_macro_mae']:+.4f}{interval}.")
        if 'adaptive' in rows:
            r = rows['adaptive']
            tests = [model(r, 'cdra_rest')['paired_vs_stimulus'], r['cdra_vs_ratings'],
                     r['cdra_vs_population_residual']]
            supported = all(v.get('id_bootstrap_95pct', [0, 0])[1] < 0 for v in tests)
            lines.extend(['', ('The primary matched test supports lower MAE for neural CDRA versus all three reference models.'
                              if supported else 'The primary matched test does not establish a neural CDRA advantage over all three reference models.')])
        direct = out / 'paired_neural_vs_linear.json'
        if direct.is_file():
            comparisons = json.loads(direct.read_text())
            match = next((r for r in comparisons if r['panel'] == 'day_1_2_k10' and r['dose'] == 10 and
                          r['calibration'] == 'previous' and r['family'] == 'adaptive'), None)
            if match:
                est = match['delta_vs_linear_cdra']
                lo, hi = est.get('id_bootstrap_95pct', (None, None))
                interval = f' [{lo:+.4f}, {hi:+.4f}]' if lo is not None else ''
                lines.append(f"Neural CDRA minus linear CDRA changed MAE by {est['delta_macro_mae']:+.4f}{interval}.")
        lines.extend(['', 'Intervals use a participant-ID bootstrap. Shared stimuli and unresolved cross-cohort linking may create dependence.',
                      'The alignment diagnostic measures sensitivity to within-session reassignment of physiology.'])
        (out / 'scientific_results.md').write_text('\n'.join(lines) + '\n')
