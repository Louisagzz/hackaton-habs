"""Descriptive missingness and fixed-manifest expansion planning. No downloads."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/eda'))
from population import write_json


def descriptive_bias(out):
    table=pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv')
    table=table[table.eligible_arousal & table.eligible_valence].copy()
    table['GSR_group']=table.available_gsr.map({True:'complete',False:'missing_GSR'})
    protocols={}
    for p in table.source_metadata.unique():
        document=json.loads((ROOT/'data'/p).read_text());protocols[p]=document['dataset_export']['protocol']
    table['protocol']=table.source_metadata.map(protocols)
    catalog=pd.read_csv(ROOT/'data/videos/videos.csv')[['video','category']]
    table=table.merge(catalog,on='video',how='left',validate='many_to_one')
    grouped=[]
    for groups,name in [(['GSR_group'],'overall'),(['cohort','GSR_group'],'cohort'),(['protocol','GSR_group'],'protocol')]:
        frame=table.groupby(groups).agg(n=('trial_uid','size'),IDs=('participant_id','nunique'),
            arousal_n=('target_arousal','count'),arousal_mean=('target_arousal','mean'),arousal_sd=('target_arousal','std'),arousal_median=('target_arousal','median'),
            valence_n=('target_valence','count'),valence_mean=('target_valence','mean'),valence_sd=('target_valence','std'),valence_median=('target_valence','median'),
            subjective_n=('target_subjective_1','count')).reset_index()
        frame.to_csv(out/f'selection_bias_{name}.csv',index=False)
        if name=='overall':grouped=frame.to_dict('records')
    for column in ['protocol','category','theme','cohort']:
        table.groupby(column,dropna=False).agg(eligible=('trial_uid','size'),gsr_available=('available_gsr','sum'),IDs=('participant_id','nunique')).reset_index().to_csv(out/f'GSR_eligibility_by_{column}.csv',index=False)
    summary={'population':'All 439 otherwise eligible pilot rows; descriptive only, including reserved groups as explicitly requested',
        'complete_rows':int(table.available_gsr.sum()),'missing_rows':int((~table.available_gsr).sum()),'target_distributions':grouped,
        'complete_IDs':table.loc[table.available_gsr,'participant_id'].nunique(),'missing_IDs':table.loc[~table.available_gsr,'participant_id'].nunique(),
        'quality_thresholds_changed':False,'used_for_model_tuning':False,
        'strategy':'EEG+respiration core on all eligible rows; GSR comparisons only on identical complete-case rows; future fixed mask-aware fallback, never counterfeit an absent modality.'}
    write_json(out/'selection_bias_summary_internal.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,target in zip(axes,['arousal','valence'],strict=True):
        data=[table.loc[table.GSR_group.eq(g),'target_'+target] for g in ['complete','missing_GSR']]
        ax.boxplot(data,tick_labels=['Complete n=275','Missing GSR n=164'],showfliers=False)
        ax.set(ylabel=f'{target} (1–9)',title='Descriptive selection; not a modality effect')
    fig.tight_layout();fig.savefig(out/'selection_bias.png',dpi=220);fig.savefig(out/'selection_bias.pdf');plt.close(fig)
    return summary


def expansion(out):
    m10=json.loads((ROOT/'reports/eda/pilot_10_internal.json').read_text())
    path25=ROOT/'reports/eda/pilot_25_internal.json';m25=json.loads(path25.read_text())
    assert m10['revision']==m25['revision']=='3fea05994e17494a4da6b1d50ad7b7e8d4cdb096'
    paths10={x['path'] for x in m10['files']};paths25={x['path'] for x in m25['files']}
    assert paths10<=paths25
    remote=json.loads((ROOT/'data/remote_files.json').read_text());remote={x['path']:x['size'] for x in remote['files']}
    file_rows=[]
    for item in m25['files']:
        p=ROOT/'data'/item['path'];assert remote[item['path']]==item['size']
        status='present_size_ok' if p.is_file() and p.stat().st_size==item['size'] else 'size_mismatch' if p.exists() else 'absent'
        file_rows.append({**item,'in_10ID_manifest':item['path'] in paths10,'status':status})
    files=pd.DataFrame(file_rows);files.to_csv(out/'expansion_files_internal.csv',index=False)
    frozen=pd.read_csv(ROOT/'reports/eda/splits_internal/participant.csv');frozen=frozen[frozen.split.ne('excluded')]
    if frozen.groupby('participant_id').split.nunique().gt(1).any():raise ValueError('ambiguous_frozen_group')
    assignment=frozen.drop_duplicates('participant_id').set_index('participant_id').split
    people=pd.DataFrame(m25['participants']);people['frozen_split']=people.participant_id.map(assignment)
    assert people.frozen_split.notna().all() and people.participant_id.nunique()==25
    people.to_csv(out/'expansion_participants_internal.csv',index=False)
    crosstab=pd.crosstab(people.cohort,people.frozen_split);crosstab.to_csv(out/'expansion_cohort_split_counts.csv')
    usage=shutil.disk_usage(ROOT/'data')
    missing=files[files.status.eq('absent')]
    plan={'repo_id':m25['repo_id'],'revision':m25['revision'],'source_manifest_sha256':hashlib.sha256(path25.read_bytes()).hexdigest(),
        'files':missing[['path','size']].to_dict('records'),'total_bytes':int(missing['size'].sum()),'download_authorized':False}
    write_json(out/'additional_allowlist_internal.json',plan)
    summary={'checked_at':datetime.now(ZoneInfo('Europe/Paris')).isoformat(timespec='seconds'),
        'manifest_IDs':25,'manifest_files':len(files),'manifest_total_bytes':m25['total_bytes'],
        'logical_additional_files':len(paths25-paths10),'logical_additional_bytes':sum(x['size'] for x in m25['files'] if x['path'] not in paths10),
        'actual_missing_files':len(missing),'actual_missing_bytes':int(missing['size'].sum()),
        'actual_missing_BDFs':int(missing.path.str.endswith('.bdf').sum()),
        'size_mismatch_files':int(files.status.eq('size_mismatch').sum()),
        'present_size_ok_files':int(files.status.eq('present_size_ok').sum()),
        'shared_filesystem_free_bytes':usage.free,'workspace_writable':os.access(ROOT/'data',os.W_OK),
        'user_quota_verified':False,'quota_tool_available':shutil.which('quota') is not None,
        'split_counts':people.frozen_split.value_counts().to_dict(),'cohort_split_counts':crosstab.reset_index().to_dict('records'),
        'cohort4_training_IDs':int((people.cohort.eq(4)&people.frozen_split.eq('train')).sum()),
        'test_cohorts':sorted(people.loc[people.frozen_split.eq('test'),'cohort'].unique().tolist()),
        'selection_frozen_before_development':True,'subjects_reselected_by_performance':False,
        'decision':'Conditional 25-ID engineering expansion only; one cohort-4 training ID remains insufficient for cohort-specific generalization. No download in this task.'}
    write_json(out/'expansion_summary_internal.json',summary)
    return summary


if __name__=='__main__':
    os.umask(0o077);out=ROOT/'reports/phase35'
    timing=pd.read_csv(ROOT/'reports/phase3/timing_catalog_internal.csv')
    difference=timing.tal_marker_interval_s-timing.catalog_duration_s.clip(upper=10)
    write_json(out/'paper_timing_comparison_internal.json',{'pilot_media_events':len(timing),
        'source_catalog_duration_below_10s_events':int(timing.catalog_duration_s.lt(10).sum()),
        'marker_interval_below_9s_events':int(timing.tal_marker_interval_s.lt(9).sum()),
        'marker_minus_min_10_catalog_s':difference.describe().to_dict(),
        'primary_window_unchanged':[1,9],'proposed_not_executed_sensitivity':[1,6],
        'interpretation':'Consistent with nominal ten-second presentation and shorter source clips plus timing offsets; not physical-frame validation.'})
    descriptive_bias(out);r=expansion(out)
    print(f"Plan only: {r['actual_missing_files']} absent files ({r['actual_missing_BDFs']} BDFs), {r['actual_missing_bytes']:,} additional bytes. 25-ID split: {r['split_counts']}. No download.")
