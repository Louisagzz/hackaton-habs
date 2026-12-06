"""Audit saved Phase 5 artifacts and render figures without fitting models."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crossday_full_design import SPLITS, sha256
from habs_phase5_evaluate import PRIMARY


def audit(root, replay, out):
    inputs = ('evaluation.json', 'matched_development_results.csv',
              'training_provenance.csv', 'rating_reliability.json')
    hashes = {name: sha256(root / name) for name in inputs}
    if any(sha256(replay / name) != checksum for name, checksum in hashes.items()):
        raise ValueError('Phase 5 evaluation replay differs from saved outputs')
    protocol = json.loads((root / 'protocol/frozen_internal.json').read_text())
    if (sha256(root / 'protocol/source_internal.csv') != protocol['source_rows_sha256'] or
            sha256(SPLITS) != protocol['frozen_assignment_sha256'] or
            sha256(root.parent / 'habs_architecture_baselines/data/manifest.json') != protocol['source_manifest_sha256']):
        raise ValueError('Frozen Phase 5 input digest changed')
    records = pd.read_csv(root / 'training_provenance.csv')
    if len(records) != 96 or records.duplicated(['track', 'recipe', 'fold', 'seed']).any():
        raise ValueError('Neural fit inventory differs')
    for record in records.itertuples(index=False):
        folder = root / 'training' / record.track / record.recipe / f'fold_{record.fold}_seed_{record.seed}'
        history = pd.read_csv(folder / 'history.csv')
        if (len(history) != record.epochs or len(history) > protocol['max_epochs'] or
                history.epoch.ne(np.arange(1, len(history) + 1)).any() or
                int(history.loc[history.inner_macro_residual_mae.idxmin(), 'epoch']) != record.epoch_selected or
                not np.isclose(history.inner_macro_residual_mae.min(), record.inner_best)):
            raise ValueError('Neural fit history differs from recorded selection')

    training = {}
    for file in sorted((root / 'training').glob('*/*/fold_*/*')):
        if file.parent.parent.parent.name in {'attribution', 'ablations', 'v1_refit'} or file.name == 'history.csv':
            training[str(file.relative_to(root))] = sha256(file)
    for file in sorted((root / 'training').glob('*/*.json')):
        training[str(file.relative_to(root))] = sha256(file)
    evaluation = json.loads((root / 'evaluation.json').read_text())
    d = pd.DataFrame(evaluation['results'])
    primary = d[(d.panel == PRIMARY[0]) & (d.dose == PRIMARY[1]) & (d.arm == PRIMARY[2])].copy()
    if (len(d) != 9450 or len(primary) != 150 or set(primary.queries) != {2416} or
            set(primary.participants) != {61} or primary.query_sha256.nunique() != 1):
        raise ValueError('Unexpected saved evaluation coverage')
    source = Path(__file__).resolve().parent
    dependencies = sorted({*source.glob('habs_phase5_*.py'), source / 'habs_crossday_baseline.py',
                           source / 'habs_representation_models.py', source / 'crossday_full_design.py',
                           source / 'crossday_full_linear.py', source / 'habs_phase6.py',
                           source / 'habs_phase6_variance.py', source.parent / 'shared' / 'eda' / 'deep_stats.py'})
    tracked_root = source.parent
    code = {str(f.relative_to(tracked_root)): sha256(f) for f in dependencies}
    runtime = {}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'matplotlib', 'pyEDFlib'):
        try:
            runtime[name] = version(name)
        except PackageNotFoundError:
            runtime[name] = None
    pins = sorted((root / 'protocol').glob('*.json'))
    cache = sorted((root / 'cache').glob('*'))
    foundation = root.parent / 'research_phase4/foundation'
    prerequisites = [*pins, *cache, foundation / 'foundation_provenance.json',
                     foundation / 'labram-base.pth', foundation / 'labram_author_embeddings.npy',
                     root.parent / 'research_phase3/habs/embeddings_internal.npy',
                     root.parent / 'research_phase4/foundation/native_complete.json']
    verification = dict(
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        code_sha256=code, python=platform.python_version(), replay_environment=runtime,
        evaluation_sha256=hashes, archived_non_neural_fit_files=training,
        neural_audit=dict(fits=len(records), recipes=records.groupby(['track', 'recipe']).ngroups,
                          epochs=[int(records.epochs.min()), int(records.epochs.max())],
                          checkpoint_and_oof_digests='verified by replay evaluator',
                          complete_index='Phase 5 training_provenance.csv'),
        prereq_sha256={str(f): sha256(f) for f in prerequisites},
        evaluation_records=len(d), unique_method_labels=int(d.method.nunique()),
        primary_query_sha256=primary.query_sha256.iloc[0],
        independent_confirmation=False,
    )
    (out / 'phase5_provenance.json').write_text(json.dumps(verification, indent=2))
    return evaluation, primary


def interval_plot(ax, names, estimates, intervals, xlabel, title):
    estimates = np.asarray(estimates)
    intervals = np.asarray(intervals)
    pos = np.arange(len(names))
    ax.hlines(pos, intervals[:, 0], intervals[:, 1], color='#356a7b', lw=1.5)
    ax.scatter(estimates, pos, color='#173a52', zorder=3)
    ax.set_yticks(pos, labels=names)
    ax.invert_yaxis()
    ax.axvline(0, color='#8b9498', linewidth=1)
    ax.grid(axis='x', alpha=.2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc='left', fontweight='bold', pad=12)


def plots(root, d, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    d = d.set_index(['method', 'mode'])
    items = [('rest/rest_concat', 'ratings_residual', 'Rest concatenation'),
             ('rest/quality', 'ratings_residual', 'Quality-aware rest'),
             ('rest/quality', 'fewshot_residual', 'Quality-aware few-shot'),
             ('rest/film', 'ratings_residual', 'FiLM'),
             ('crossday/past_session_norm', 'ratings_residual', 'Past-session normalization'),
             ('transfer/patch_attention_full', 'ratings_residual', 'Full patch attention')]
    rows = [d.loc[(method, mode)] for method, mode, _ in items]
    interval_plot(axes[0], [name for _, _, name in items], [row.delta_ratings for row in rows],
                  [row.ratings_simultaneous_ci for row in rows],
                  'MAE difference vs. ratings alone (95% simultaneous intervals)',
                  'Added value beyond ratings')
    controls = [(row, item[2]) for row, item in zip(rows, items) if pd.notna(row.comparator)]
    interval_plot(axes[1], [name for _, name in controls],
                  [row.delta_comparator for row, _ in controls],
                  [row.comparator_simultaneous_ci for row, _ in controls],
                  'MAE difference vs. corresponding neural control',
                  'Component comparisons')
    fig.savefig(out / 'phase5_matched_contrasts.pdf')
    plt.close(fig)
    probe = json.loads((root / 'latent_probes.json').read_text())
    method = list(probe)
    aggregate = probe.get('overall')
    if aggregate is not None:
        task = aggregate['task']['session']
        norm = aggregate['past_session_norm']['session']
    else:
        def find_summary(doc):
            if isinstance(doc, dict):
                if {'task', 'past_session_norm'} <= doc.keys() and isinstance(doc['task'], dict):
                    if 'session' in doc['task']:
                        return doc
                for item in doc.values():
                    found = find_summary(item)
                    if found is not None:
                        return found
            return None
        found = find_summary(probe)
        if found is None:
            raise ValueError(f'No aggregate retrieval probes in {method}')
        task, norm = (found[name]['session'] for name in ('task', 'past_session_norm'))
    fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    bars = ax.barh(['Task embedding', 'Past-session normalization'], [100 * task, 100 * norm],
                   color=['#356a7b', '#a8bdc6'])
    ax.bar_label(bars, fmt='%.2f%%', padding=5)
    ax.set_xlim(0, 60)
    ax.set_xlabel('Session retrieval (%)')
    ax.set_title('Session retrieval from EEG', loc='left', fontweight='bold')
    ax.invert_yaxis()
    fig.savefig(out / 'phase5_session_retrieval.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('reports'))
    args = parser.parse_args()
    os.umask(0o077)
    phase5 = args.root / 'research_phase5'
    phase6 = args.root / 'research_phase6'
    _, primary = audit(phase5, phase6 / 'phase5_replay', phase5)
    plots(phase5, primary, phase5)


if __name__ == '__main__':
    main()
