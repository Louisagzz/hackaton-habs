"""Additional prespecified descriptive audits: demographics, category overlap, source composition."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from full_dataset import ROOT,write,save

BASE=ROOT/'reports/phase5'


def run():
    l=pd.read_csv(ROOT/'data/labels_train.csv',na_values=['TESTSUBJECT']);p=pd.read_csv(ROOT/'data/participants_train.csv',na_values=['TESTSUBJECT'])
    l=l[l.rating_valence.between(1,9)&l.rating_arousal.between(1,9)].copy()
    results={};associations=[]
    for target in ['valence','arousal']:
        col='rating_'+target;l['residual_'+target]=l[col]-l.groupby('video')[col].transform('mean')
        individual=l.groupby('participant_id').agg(cohort=('cohort','first'),response=(col,'mean'),video_centered_response=('residual_'+target,'mean')).reset_index().merge(p[['participant_id','age','gender']],on='participant_id',how='left',validate='one_to_one')
        for cohort,g in individual.groupby('cohort'):
            a=g.dropna(subset=['age']);assoc={'target':target,'cohort':cohort,'IDs_with_age':len(a),'age_response_spearman':spearmanr(a.age,a.response).statistic,'age_video_centered_spearman':spearmanr(a.age,a.video_centered_response).statistic}
            for gender,sub in g.dropna(subset=['gender']).groupby('gender'):
                if len(sub)>=5:associations.append({**assoc,'gender':gender,'gender_IDs':len(sub),'gender_mean_ID_response':sub.response.mean()})
    save(BASE,'demographic_response_audit',pd.DataFrame(associations))
    e=l.dropna(subset=['self_reported_emotion_1','expected_emotion_label','default_emotion_label']).copy()
    e['expected_mismatch']=e.expected_emotion_label.ne(e.self_reported_emotion_1).astype(float);e['default_mismatch']=e.default_emotion_label.ne(e.self_reported_emotion_1).astype(float)
    results['expectation_source_composition']=e.groupby('expected_emotion_source').agg(n=('video','size'),IDs=('participant_id','nunique'),expected_mismatch=('expected_mismatch','mean'),same_rows_default_mismatch=('default_mismatch','mean')).to_dict('index')
    labels=sorted(e.self_reported_emotion_1.unique());distributions={}
    for name,g in e.groupby('self_reported_emotion_1'):
        hist,_,_=np.histogram2d(g.rating_valence,g.rating_arousal,bins=np.linspace(.5,9.5,10));distributions[name]=(hist/hist.sum()).ravel()
    overlap=[]
    for i,a in enumerate(labels):
        for b in labels[i+1:]:overlap.append({'emotion_a':a,'emotion_b':b,'Bhattacharyya_9x9':np.sqrt(distributions[a]*distributions[b]).sum()})
    save(BASE,'category_VA_overlap',pd.DataFrame(overlap).sort_values('Bhattacharyya_9x9',ascending=False))
    results['category_overlap_definition']='Sum sqrt(p_bin*q_bin), fixed 9x9 valence-arousal bins; 0 disjoint, 1 identical; descriptive without classifier fitting.'
    results['highest_category_overlap']=pd.DataFrame(overlap).sort_values('Bhattacharyya_9x9',ascending=False).head(5).to_dict('records')
    population=json.loads((BASE/'descriptive_results.json').read_text())['population']
    results['demographic_known_records']={'age':int(p.age.notna().sum()),'gender':int(p.gender.notna().sum()),'known_female':int(p.gender.eq('Female').sum()),'known_male':int(p.gender.eq('Male').sum()),'age_mean':p.age.mean(),'age_sd':p.age.std()}
    ordered=l.sort_values(['participant_id','video_theme','video','day','start_marker']).copy()
    ordered['half']=ordered.groupby(['participant_id','video_theme']).cumcount()%2
    residualized={}
    for target in ['valence','arousal']:
        field='rating_'+target;theme=['cohort','video_theme'];own=['cohort','video_theme','participant_id']
        n=ordered.groupby(theme)[field].transform('count')-ordered.groupby(own)[field].transform('count')
        total=ordered.groupby(theme)[field].transform('sum')-ordered.groupby(own)[field].transform('sum')
        ordered['residual']=ordered[field]-total/n
        support=ordered.groupby(theme).participant_id.transform('nunique')-1
        ordered.loc[support<5,'residual']=np.nan
        halves=ordered.groupby(['participant_id','video_theme','half']).residual.mean().unstack().dropna()
        residualized[target]={'ID_theme_cells':len(halves),'IDs':halves.index.get_level_values(0).nunique(),'LOO_cohort_theme_centered_half_correlation':halves.corr().iloc[0,1]}
    raw_labels=pd.read_csv(ROOT/'data/labels_train.csv',dtype='string')
    released=pd.read_csv(ROOT/'data/labels_train.csv',na_values=['TESTSUBJECT']).loc[~raw_labels.eq('TESTSUBJECT').any(axis=1)]
    markers=pd.read_csv(ROOT/'data/markers.csv');expected_end=released.start_marker.map(markers.set_index('Start Marker')['End Marker'])
    results['marker_pair_audit']={'released_rows':len(released),'unmapped_starts':int(expected_end.isna().sum()),'end_code_mismatches':int(expected_end.ne(released.end_marker).sum())}
    results['presentation_order_available']=released.groupby('cohort').video_presentation_order.count().to_dict()
    results['theme_portfolio_residualized']=residualized
    write(BASE/'additional_results.json',results)
    print(json.dumps(results,indent=2,default=str))


if __name__=='__main__':run()
