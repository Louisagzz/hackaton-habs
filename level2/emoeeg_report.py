"""Aggregate measured EmoEEG-MC fold scores and generate benchmark figures."""
import argparse
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emoeeg_crosscontext import REFERENCE


def interval(values):
    values = np.asarray(values)
    rng = np.random.default_rng(2026)
    means = rng.choice(values,(6000,len(values)),replace=True).mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def aggregate(folder, control):
    scores, comparisons = [], []
    k_cols = ['id','fold','direction']
    for kind in ('de','psd'):
        data = pd.read_csv(folder/f'{kind}_folds.csv')
        if len(data) != 1728 or data.duplicated(k_cols+['scope','classes','protocol']).any():
            raise ValueError('Missing or duplicated external folds')
        for (scope,classes,method), group in data.groupby(['scope','classes','protocol']):
            participants = group.groupby('id').accuracy.mean()
            if len(participants) != 54:
                raise ValueError('Fold coverage differs between methods')
            val_counts = group.convergence_warnings.fillna(0).gt(0)
            inner = group.shared_inner_convergence_warnings.fillna(0).gt(0) if scope=='cross' else val_counts
            accuracy = float(participants.mean())
            scores.append(dict(kind=kind,scope=scope,classes=classes,protocol=method,
                               accuracy=accuracy,ci95=interval(participants),participants=len(participants),
                               folds=len(group),mean_selected_inner=float(group.inner_accuracy.mean()),
                               folds_with_recorded_warnings=int(val_counts.sum()),
                               folds_linked_to_inner_warning=int(inner.sum()),
                               published_de_reference=REFERENCE[scope,classes] if kind=='de' else None))
        for (scope,classes), group in data.groupby(['scope','classes']):
            paired = group.pivot(index=k_cols,columns='protocol',values='accuracy')
            delta = (paired.source_only-paired.paper_reconstruction).groupby(level='id').mean()
            comparisons.append(dict(kind=kind,scope=scope,classes=classes,
                                    left='source_only',right='paper_reconstruction',
                                    difference=float(delta.mean()),ci95=interval(delta)))
        if control and kind=='de':
            l2 = pd.read_csv(control/'de_folds.csv')
            l1 = data.loc[data.scope.eq('within')]
            for (classes,method), subset in l1.groupby(['classes','protocol']):
                matched = subset.merge(l2.loc[l2.classes.eq(classes) & l2.protocol.eq(method)],
                                       on=k_cols,validate='one_to_one',suffixes=('_l1','_l2'))
                if len(matched) != 324:
                    raise ValueError('L2 control changed the within-subject query coverage')
                coef = (matched.accuracy_l1-matched.accuracy_l2).groupby(matched.id).mean()
                comparisons.append(dict(kind=kind,scope='within',classes=classes,protocol=method,
                                        left='l1',right='l2',difference=float(coef.mean()),ci95=interval(coef),
                                        l2_accuracy=float(matched.groupby('id').accuracy_l2.mean().mean())))
    return scores,comparisons


def plots(output, records):
    cells = [('within',2),('within',7),('cross',2),('cross',7)]
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(12,5.4),layout='constrained')
    for kind, ax in zip(('de','psd'),axes):
        for j, (method, color, label) in enumerate([
            ('paper_reconstruction','#27597e','Paper-design reconstruction'),
            ('source_only','#d37845','Source-only evaluation'),
        ]):
            by = {(r['scope'],r['classes']):r for r in records if r['kind']==kind and r['protocol']==method}
            expected = [by[cell] for cell in cells]
            v = np.array([r['accuracy'] for r in expected])*100
            low, high = np.array([r['ci95'] for r in expected]).T*100
            ax.errorbar(np.arange(len(cells))+(j-.5)*.20,v,yerr=[v-low,high-v],fmt='o',color=color,
                        capsize=3,label=label)
        if kind=='de':
            ax.scatter(np.arange(len(cells)),[100*REFERENCE[c] for c in cells],marker='D',
                       facecolors='none',edgecolors='#1d2430',label='Published DE reference')
        ax.scatter(np.arange(len(cells)),[100/c[1] for c in cells],marker='_',s=195,
                   color='#7b7d85',label='Balanced chance')
        ax.set_xticks(range(len(cells)),['Within\n2 classes','Within\n7 classes','Cross\n2 classes','Cross\n7 classes'])
        ax.set_title(kind.upper())
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.16)
    axes[0].set_ylabel('Participant-macro accuracy (%)')
    axes[0].legend(loc='upper right',fontsize=8,frameon=False)
    fig.suptitle('EmoEEG-MC cross-context L1-SVM · 54 complete participants · 95% intervals')
    fig.savefig(output/'accuracy_comparison.png',dpi=190,facecolor='white',bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--control',type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    records,pairs = aggregate(args.results,args.control)
    (args.results/'comparison.json').write_text(json.dumps(dict(scores=records,paired=pairs),indent=2)+'\n')
    pd.DataFrame(records).to_csv(args.results/'comparison.csv',index=False)
    pd.DataFrame(pairs).to_csv(args.results/'paired_comparison.csv',index=False)
    plots(args.results,records)


if __name__ == '__main__':
    main()
