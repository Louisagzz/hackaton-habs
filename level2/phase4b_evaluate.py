"""Focused paired LOPO and nested tuning on an explicit private training scope."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from phase4a_models import AdditiveRidge,GSRFallback,development_rows,nested_alpha,without_targets,PRIMARY_ALPHA
from expansion import private_json
from remote_inventory import REVISION

SPECS={'mean':{},'stimulus':{'stimulus':True},'stim_resp':{'stimulus':True,'modalities':('resp',)},
       'stim_eeg':{'stimulus':True,'modalities':('eeg',)},'stim_core':{'stimulus':True,'modalities':('eeg','resp')}}


def evaluate(features,scope_path,out,targets=('arousal',)):
    os.umask(0o077);out=Path(out);out.mkdir(parents=True,exist_ok=True);out.chmod(0o700)
    scope=json.loads(Path(scope_path).read_text());ids=scope['training_ids']
    if scope.get('revision')!=REVISION:raise ValueError('unexpected_scope_revision')
    if len(ids)!=5 or len(set(ids))!=5:raise ValueError('only_current_five_ID_development_allowed')
    raw=pd.read_csv(features);train=development_rows(raw.loc[raw.participant_id.isin(ids)],ids)
    if not train.dataset_revision.eq(REVISION).all():raise ValueError('unexpected_feature_revision')
    records=[];folds=[];choices=[]
    for target in targets:
        if target not in ('arousal','valence'):raise ValueError('unknown_target')
        for panel in ('core','complete'):
            mask=train['eligible_'+target].eq(True)&pd.to_numeric(train['target_'+target],errors='coerce').between(1,9)
            for m in ('eeg','resp')+(('gsr',) if panel=='complete' else ()):
                mask &= train['available_'+m].eq(True)&train['rest_available_'+m].eq(True)&train.rest_baseline_prevideo.eq(True)
            frame=train.loc[mask];specs=dict(SPECS)
            if panel=='complete':specs['stim_full']={'stimulus':True,'modalities':('eeg','resp','gsr')}
            specs.update({k+'_rest':{**v,'normalized':True} for k,v in list(specs.items()) if v.get('modalities')})
            frame.groupby('cohort').agg(rows=('trial_uid','size'),IDs=('participant_id','nunique'),gsr_valid=('available_gsr','sum')).reset_index().to_csv(out/f'{target}_{panel}_coverage.csv',index=False)
            for pid in ids:
                fit=frame[frame.participant_id.ne(pid)];score=frame[frame.participant_id.eq(pid)]
                folds.append({'target':target,'panel':panel,'heldout_ID':pid,'fit_IDs':sorted(fit.participant_id.unique()),'score_rows':len(score),
                              'row_sha256':hashlib.sha256('\n'.join(sorted(score.trial_uid)).encode()).hexdigest()})
                if score.empty:continue
                for recipe,spec in specs.items():
                    specific={**spec,'target':target,'allowed_ids':ids}
                    # Keep rest ablations fixed; primary recipes and optional GSR are nested.
                    for method in ('fixed',) if recipe.endswith('_rest') else ('fixed','nested'):
                        alpha=PRIMARY_ALPHA;grid=[]
                        if method=='nested' and recipe!='mean':alpha,grid=nested_alpha(fit,specific)
                        choices.append({'target':target,'panel':panel,'heldout_ID':pid,'recipe':recipe,'method':method,'alpha':alpha,'inner':grid})
                        model=AdditiveRidge(**specific,alpha=alpha).fit(fit)
                        prediction=model.predict(without_targets(score))
                        for row,p in zip(score.itertuples(),prediction,strict=True):
                            y=getattr(row,'target_'+target)
                            records.append({'target':target,'panel':panel,'method':method,'recipe':recipe,'participant_id':pid,'trial_uid':row.trial_uid,'prediction':p,'absolute_error':abs(p-y)})
                if panel=='core':
                    for recipe,use_gsr in [('fallback',True),('routing_without_gsr',False)]:
                        model=GSRFallback(target=target,allowed_ids=ids,use_gsr=use_gsr).fit(fit)
                        for row,p in zip(score.itertuples(),model.predict(without_targets(score)),strict=True):
                            records.append({'target':target,'panel':panel,'method':'fixed','recipe':recipe,'participant_id':pid,'trial_uid':row.trial_uid,'prediction':p,'absolute_error':abs(p-getattr(row,'target_'+target))})
    pred=pd.DataFrame(records);pred.to_csv(out/'predictions_internal.csv',index=False)
    summary=[];paired=[]
    for (target,panel,method),group in pred.groupby(['target','panel','method']):
        stimulus=group[group.recipe.eq('stimulus')].set_index('trial_uid');mean=group[group.recipe.eq('mean')].set_index('trial_uid')
        for recipe,rows in group.groupby('recipe'):
            rows=rows.set_index('trial_uid')
            if set(rows.index)!=set(stimulus.index) or not rows.index.is_unique:raise ValueError('unmatched_rows')
            delta=rows.absolute_error-stimulus.absolute_error.reindex(rows.index)
            delta_mean=rows.absolute_error-mean.absolute_error.reindex(rows.index)
            per_id=pd.DataFrame({'participant_id':rows.participant_id,'error':rows.absolute_error,'delta_stimulus':delta,'delta_mean':delta_mean}).groupby('participant_id').mean()
            for pid,row in per_id.iterrows():paired.append({'target':target,'panel':panel,'method':method,'recipe':recipe,'participant_id':pid,**row.to_dict()})
            summary.append({'target':target,'panel':panel,'method':method,'recipe':recipe,'rows':len(rows),'IDs':len(per_id),'mae':rows.absolute_error.mean(),
                'macro_mae':per_id.error.mean(),'delta_stimulus':delta.mean(),'macro_delta_stimulus':per_id.delta_stimulus.mean(),
                'delta_mean':delta_mean.mean(),'macro_delta_mean':per_id.delta_mean.mean(),'better_stimulus_folds':int(per_id.delta_stimulus.lt(-1e-10).sum())})
    pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_per_group_internal.csv',index=False)
    private_json(out/'scope_internal.json',{'training_ids':ids,'target_list':targets,'folds':folds,'choices':choices,'reserved_evaluated':False,'inference_limitation':'5/4 independent training IDs only',
        'feature_sha256':hashlib.sha256(Path(features).read_bytes()).hexdigest(),'scope_sha256':hashlib.sha256(Path(scope_path).read_bytes()).hexdigest()})
    print('Paired development evaluation complete; no reserved participants evaluated.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--features',type=Path,required=True);parser.add_argument('--scope',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--include-valence',action='store_true');args=parser.parse_args()
    evaluate(args.features,args.scope,args.out,('arousal','valence') if args.include_valence else ('arousal',))
