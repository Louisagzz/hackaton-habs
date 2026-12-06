"""Join completed classical experiment summaries while preserving protocol labels."""
import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np


def render(frame, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = {'within_subject_within_context': 'Within context · same subject',
              'within_subject_cross_context': 'Cross context · same subject',
              'loso_cross_context': 'Cross context · held-out subject'}
    fig, axes = plt.subplots(2,3,figsize=(13,6.8),layout='constrained')
    comparisons = [('l1','paper_reconstruction','#315d80','o'),
                   ('l1','source_only','#5b8db1','s'),
                   ('l2','paper_reconstruction','#b2633d','o'),
                   ('l2','source_only','#d4946c','s')]
    for row, feature in enumerate(('de','psd')):
        for col, (scope, title) in enumerate(labels.items()):
            ax=axes[row,col]
            d=frame.loc[frame.feature.eq(feature)&frame.scope.eq(scope)]
            for i,(penalty,protocol,color,marker) in enumerate(comparisons):
                v=d.loc[d.penalty.eq(penalty)&d.protocol.eq(protocol)].sort_values('classes')
                x=np.arange(len(v))+(i-1.5)*.13
                score=100*v.accuracy.to_numpy()
                low,high=np.array(v.ci95.tolist()).T*100
                name=penalty.upper()+ (' adaptive LDS' if protocol=='paper_reconstruction' else ' source-only LDS')
                ax.errorbar(x,score,yerr=np.stack([score-low,high-score]),fmt=marker,capsize=2,color=color,label=name)
            ax.hlines([50,100/7],[-.32,.68],[.32,1.32],color='#7a7e85',ls='--',lw=1)
            ax.set_xticks([0,1],['Binary','Seven classes'])
            ax.set_ylim(4,71)
            ax.grid(axis='y',alpha=.15)
            ax.spines[['top','right']].set_visible(False)
            if row==0:
                ax.set_title(title)
            if col==0:
                ax.set_ylabel(feature.upper()+' · macro accuracy (%)')
    axes[-1,1].legend(loc='upper center',bbox_to_anchor=(.5,-.21),ncol=4,fontsize=8,frameon=False)
    fig.suptitle('EmoEEG-MC classical evaluation · 54 complete participants · 95% intervals')
    fig.savefig(out,dpi=190,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def from_selection(path, scope):
    result=json.loads(path.read_text())
    cfg=result['config']
    protocol='paper_reconstruction' if cfg['representation']=='adaptive_lds' else 'source_only'
    for k in (2,7):
        group=result['results'][f'complete/{k}']
        nested=group['metrics']['nested']
        yield dict(feature=cfg['feature'],penalty=cfg['penalty'],protocol=protocol,
                   scope=scope,classes=k,accuracy=nested['mean'],ci95=nested['ci95'],
                   ids=nested['ids'],folds=group['folds'],
                   shuffled_trial_accuracy=group['metrics']['null_nested']['mean'],
                   outer_warnings=group['outer_warnings'],inner_warnings=group['inner_warnings'],
                   parent=str(path.parent))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    r=args.root
    rows=[]
    for feature in ('de','psd'):
        for penalty in ('l1','l2'):
            for rep in ('adaptive_lds','source_lds'):
                for scope in ('within','cross'):
                    if scope=='cross' and penalty=='l1':
                        continue
                    path=r/f'{scope}_{feature}_{penalty}_{rep}'/'results.json'
                    if path.is_file():
                        rows.extend(from_selection(path,'within_subject_'+scope+'_context'))
    for feature in ('de','psd'):
        for penalty in ('l1','l2'):
            root=r.parent/'habs_architecture_baselines/emoeeg_results' if penalty=='l1' else r/f'loso_l2_{feature}'
            path=root/f'{feature}_results.json'
            if penalty=='l2' and not path.is_file():
                root=r/f'loso_l2_{feature}_newton'
                path=root/f'{feature}_results.json'
            if not path.is_file():
                continue
            result=json.loads(path.read_text())
            for v in result['results']:
                scope='loso_cross_context' if v['scope']=='cross' else 'within_subject_cross_context'
                rows.append(dict(feature=feature,penalty=penalty,protocol=v['protocol'],
                                 scope=scope,classes=v['classes'],accuracy=v['accuracy'],ci95=v['ci95'],
                                 ids=54,folds=v['folds'],
                                 folds_with_warnings=v['folds_with_recorded_solver_warning'],parent=str(root)))
    frame=pd.DataFrame(rows)
    keys=['feature','penalty','protocol','scope','classes']
    if frame.duplicated(keys).any():
        raise ValueError('Duplicate classical comparison')
    if (len(frame)!=48 or not frame.ids.eq(54).all()) and not args.allow_partial:
        raise ValueError('Classical grid incomplete')
    published={('within_subject_cross_context','l1',2):.667,('within_subject_cross_context','l1',7):.289,
               ('within_subject_cross_context','l2',2):.576,('within_subject_cross_context','l2',7):.208,
               ('loso_cross_context','l1',2):.605,('loso_cross_context','l1',7):.215}
    frame['published_de_accuracy']=[published.get((x.scope,x.penalty,x.classes)) if x.feature=='de'
                                   else None for x in frame.itertuples()]
    frame['gap_pp']=100*(frame.accuracy-frame.published_de_accuracy)
    frame.sort_values(keys).to_csv(r/('classical_partial.csv' if args.allow_partial else 'classical_matrix.csv'),index=False)
    if not args.allow_partial:
        render(frame,r/'classical_matrix.png')
    print(frame.groupby(['feature','scope']).size().to_string())


if __name__=='__main__':
    main()
