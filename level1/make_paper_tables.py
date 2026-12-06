"""Render aggregate Level 1 graphics and LaTeX tables from the saved evaluation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('paper',type=Path)
    a=parser.parse_args()
    p=json.loads(a.results.read_text())
    r=p['panels']['primary_shared']
    panels=['primary_shared','distinct_train_donors_validation_raters','shared_opening_8_s',
            'shared_verified_gsr','shared_compact_gsr','fixed_5_donors','fixed_10_donors']
    labels=['Primary','Disjoint viewers','Opening 8 s','Cached EEG + GSR','Compact EEG + GSR','Five donors','Ten donors']
    names={'B0':'Fold mean','S':'Audiovisual','P':'Physiology','S+P':'Audiovisual + physiology'}
    figures=a.paper/'figures'
    tables=a.paper/'tables'
    for folder in (figures,tables):
        folder.mkdir(parents=True,exist_ok=True)
    colors=['#bec7cc','#3d6581','#779380','#b85931']
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout='constrained',sharey=True)
    for ax,target in zip(axes,('arousal','valence')):
        panel=r['targets'][f'rating_{target}']
        ax.barh(list(names.values()),[panel[m]['r2'] for m in names],color=colors)
        ax.invert_yaxis() if target=='arousal' else None
        ax.axvline(0,color='#16232d',lw=.8)
        ax.set_title(target.capitalize(),loc='left',fontweight='bold')
        ax.set_xlabel('Theme-held-out $R^2$')
        ax.grid(axis='x',alpha=.2)
    fig.savefig(figures/'level1_primary.pdf',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,4.2),layout='constrained',sharey=True)
    for ax,target in zip(axes,('arousal','valence')):
        for i,k in enumerate(panels):
            b=p['panels'][k]['targets'][f'rating_{target}']['combined_minus_sensory']['mae']
            lo,hi=b['simultaneous_95' if i==0 else 'paired_95']
            ax.hlines(i,lo,hi,color='#6b8494')
            ax.scatter(b['delta'],i,color='#194768',zorder=3)
        ax.set_yticks(range(len(labels)),labels=labels)
        ax.set_xlabel('MAE change, combined minus audiovisual')
        ax.set_title(target.capitalize(),loc='left',fontweight='bold')
        ax.axvline(0,color='#16232d',lw=.8)
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    fig.savefig(figures/'level1_sensitivity.pdf',bbox_inches='tight')
    plt.close(fig)

    out=[r'\begin{tabular}{llrrrr}',r'\toprule',
         r'Rating & Model & MAE & RMSE & $R^2$ & Spearman $\rho$ \\',r'\midrule']
    for target in ('arousal','valence'):
        for method in names:
            d=r['targets'][f'rating_{target}'][method]
            out.append(f"{target.capitalize()} & {names[method]} & "+' & '.join(f'{d[k]:.3f}' for k in ('mae','rmse','r2','spearman'))+r' \\')
    out.extend([r'\bottomrule',r'\end{tabular}'])
    (tables/'level1.tex').write_text('\n'.join(out)+'\n')
    contrasts=[r'\begin{tabular}{lrr}',r'\toprule',
               r'Panel & Arousal $\Delta$MAE [95\% interval] & Valence $\Delta$MAE [95\% interval] \\',r'\midrule']
    contrasts.append('Primary & '+' & '.join(
        f"{v['delta']:+.3f} [{v['simultaneous_95'][0]:+.3f}, {v['simultaneous_95'][1]:+.3f}]"
        for v in [r['targets'][f'rating_{t}']['combined_minus_sensory']['mae'] for t in ('arousal','valence')])+r' \\')
    for k,label in zip(panels[1:],labels[1:]):
        row=p['panels'][k]
        values=[row['targets'][f'rating_{t}']['combined_minus_sensory']['mae'] for t in ('arousal','valence')]
        contrasts.append(label+' & '+' & '.join(f"{v['delta']:+.3f} [{v['paired_95'][0]:+.3f}, {v['paired_95'][1]:+.3f}]" for v in values)+r' \\')
    contrasts.extend([r'\bottomrule',r'\end{tabular}'])
    (tables/'level1_contrasts.tex').write_text('\n'.join(contrasts)+'\n')


if __name__=='__main__':
    main()
