"""Plot selection-bias controls and matched HABS shrinkage effects."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save(fig, path):
    fig.savefig(path,dpi=190,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    root=args.root
    panels=[('selection_l2_adaptive_lds','L2-SVM'),('selection_l1','L1-SVM')]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    names=['nested','oracle','null_nested','null_oracle']
    labels=['Source-nested','Target-selected','Shuffled, nested','Shuffled, target-selected']
    for line,(path,subtitle) in enumerate(panels):
        result=json.loads((root/path/'results.json').read_text())['results']
        for col, k in enumerate((2,7)):
            ax=axes[line,col]
            metrics=result[f'complete/{k}']['metrics']
            values=np.array([metrics[m]['mean'] for m in names])*100
            lo,hi=np.array([metrics[m]['ci95'] for m in names]).T*100
            colors=['#32668f','#c2643a','#6694af','#dfa276']
            for i in range(4):
                ax.errorbar(values[i],i,xerr=[[values[i]-lo[i]],[hi[i]-values[i]]],fmt='o',
                            capsize=3,color=colors[i])
            ax.set_yticks(range(4),labels if col==0 else ['']*4)
            ax.axvline(100/k,color='#5c626b',ls='--',lw=1)
            ax.set_title(f'{subtitle} · {k} classes')
            ax.set_xlabel('Macro accuracy (%)')
            ax.invert_yaxis()
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='x',alpha=.15)
    fig.suptitle('Choosing C on scored target outcomes inflates measured accuracy\n12 participants · 72 folds per class count · 200 trial permutations per fold')
    save(fig,root/'selection_bias.png')

    rows=json.loads((root/'habs/generalization.json').read_text())['summary']
    keep=['cdra_neural_v1','pooled_62','pooled_62_constant','pooled_62_distance',
          'absolute_14','rest_14','rest_14_distance']
    titles=['Neural CDRA V1','62-channel residual','62-channel fixed shrinkage',
            '62-channel distance shrinkage','14-channel absolute','14-channel rest subtraction',
            '14-channel rest subtraction + shrinkage']
    endpoint={r['model']:r for r in rows if (r['panel'],r['dose'],r['arm'])==('day_1_2_k10',10,'previous')}
    points=np.array([endpoint[r]['delta_ratings'] for r in keep])
    lower,upper=np.array([endpoint[r]['ci95'] for r in keep]).T
    fig,ax=plt.subplots(figsize=(8.5,4.6),layout='constrained')
    ax.errorbar(points,range(len(keep)),xerr=np.stack([points-lower,upper-points]),fmt='o',color='#32668f',capsize=4)
    ax.set_yticks(range(len(keep)),titles)
    ax.invert_yaxis()
    ax.axvline(0,color='#4c515c',ls='--')
    ax.grid(axis='x',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Paired ΔMAE versus ratings-only (negative favors EEG)')
    ax.set_title('HABS physiological residual shrinkage\n16 participants · 626 queries · 10 previous-day ratings',loc='left')
    save(fig,root/'habs/shrinkage_effects.png')


if __name__=='__main__':
    main()
