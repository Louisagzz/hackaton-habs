"""Fifteen aggregate research figures; no participant-level plots or BDF reads."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'reports/phase5';OUT=ROOT/'reports/eda/full_dataset_figures'
COLORS=['#176b87','#64a893','#9c78ad','#e08b49','#5973a3']
EMOTIONS=['anger','fear','disgust','sadness','joy','surprise','excitement','relaxation','guilt','sensuality','curiosity','neutral']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'figure.dpi':130,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.constrained_layout.use':True})


def load(name):return pd.read_csv(BASE/(name+'.csv'))


def run():
    os.umask(0o077);OUT.mkdir(parents=True,exist_ok=True,mode=0o700);OUT.chmod(0o700)
    result=json.loads((BASE/'descriptive_results.json').read_text());p=result['population'];d=result['disagreement'];inventory=json.loads((BASE/'structural_inventory_internal.json').read_text())
    captions=[]
    def finish(fig,name,title,denominator,interpretation,limitations):
        fig.suptitle(title,fontsize=15,fontweight='bold')
        fig.savefig(OUT/(name+'.png'),bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
        captions.append({'id':name,'title':title,'denominator':denominator,'interpretation':interpretation,'limitations':limitations})
    cov=load('cohort_coverage');x=np.arange(len(cov))
    fig,ax=plt.subplots(1,2,figsize=(11,4));width=.26
    for i,(field,label) in enumerate([('rows','Released rows'),('rating_pairs','Rating pairs'),('subjective1','First emotion')]):ax[0].bar(x+(i-1)*width,cov[field],width,label=label)
    ax[0].set(xticks=x,xticklabels=cov.cohort.astype(int),xlabel='Cohort',ylabel='Trial rows');ax[0].legend(frameon=False)
    ax[1].bar(x,cov.subjective1/cov.rows*100,color=COLORS);ax[1].set(xticks=x,xticklabels=[f'{int(c)}\n{n} IDs' for c,n in zip(cov.cohort,cov.IDs)],xlabel='Cohort / released participant IDs',ylabel='First-report coverage (%)',ylim=(0,105))
    finish(fig,'01_cohort_coverage','Cohort 1 has ratings but no first-ranked emotion reports',f'{p["released_rows"]:,} released rows; {p["released_IDs"]} IDs','Categorical-response analysis excludes an entire acquisition cohort.','Coverage denominators differ by target; IDs need not be unique people.')
    dist=load('emotion_distributions');fig,axs=plt.subplots(2,2,figsize=(14,7),sharex=True)
    for ax in axs.flat:ax.set_facecolor('#e9edef')
    for ax,field,label in zip(axs.flat,['default_emotion_label','expected_emotion_label','self_reported_emotion_1','final_emotion_label'],['Default','Expected','First subjective','Derived final']):
        z=dist[dist.field.eq(field)].pivot(index='cohort',columns='emotion',values='n').reindex(columns=EMOTIONS)
        support=dist[dist.field.eq(field)].pivot(index='cohort',columns='emotion',values='IDs').reindex(columns=EMOTIONS)
        q=z.div(z.sum(axis=1).replace(0,np.nan),axis=0)*100;q=q.mask((support<5)&(z>0))
        im=ax.imshow(q,aspect='auto',vmin=0,vmax=40,cmap='YlGnBu');ax.set(title=label,yticks=range(5),yticklabels=range(1,6),xticks=range(12),xticklabels=EMOTIONS,ylabel='Cohort');ax.tick_params(axis='x',rotation=60)
    fig.colorbar(im,ax=list(axs.flat),label='% of observed labels',shrink=.7,pad=.02)
    finish(fig,'02_emotion_distributions','Label source changes the observed class balance',f'{p["released_rows"]:,} released rows; first reports n={p["subjective_1"]:,}','Default, expected, subjective and derived labels describe different quantities.','Gray cells: unavailable or <5 contributing IDs. Derived final labels are not independent truth.')
    cm=pd.read_csv(BASE/'confusion_conditional.csv',index_col=0);support=pd.read_csv(BASE/'confusion_ID_support.csv',index_col=0)
    fig,ax=plt.subplots(figsize=(10,7));im=ax.imshow(cm.mask((support<5)&(cm>0))*100,cmap='YlGnBu',vmin=0,vmax=65)
    ax.set(xticks=range(12),xticklabels=EMOTIONS,yticks=range(12),yticklabels=EMOTIONS,xlabel='First reported emotion',ylabel='Expected emotion');ax.tick_params(axis='x',rotation=50);fig.colorbar(im,ax=ax,label='P(report | expectation), %')
    finish(fig,'03_expectation_confusion','Expectations do not uniquely determine experienced emotion','18,876 paired trials / 211 reporting IDs','Off-diagonal reports are structured; neutral is common across expected categories.','Conditional on reporting; cohort 1 excluded. Cells with <5 IDs masked; repeated trials not independent.')
    strata=load('disagreement_strata');cat=strata[strata.grouping.eq('expected_emotion_label')].set_index('group').reindex(EMOTIONS)
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    ax[0].errorbar(cat.estimate*100,np.arange(12),xerr=np.vstack([(cat.estimate-cat.lo)*100,(cat.hi-cat.estimate)*100]),fmt='o',color=COLORS[0]);ax[0].set(yticks=range(12),yticklabels=EMOTIONS,xlabel='Expected vs first-report disagreement (%)');ax[0].axvline(d['overall']['estimate']*100,ls='--',color='gray')
    estimates=[d['personalization_delta'],d['personalization_delta_crossed']]
    ax[1].errorbar([r['estimate']*100 for r in estimates],[1,0],xerr=np.array([[(r['estimate']-r['lo'])*100 for r in estimates],[(r['hi']-r['estimate'])*100 for r in estimates]]),fmt='o',color=COLORS[3]);ax[1].axvline(0,color='gray',ls='--');ax[1].set(yticks=[0,1],yticklabels=['ID + video bootstrap','ID bootstrap'],xlabel='Expected minus default disagreement (percentage points)')
    finish(fig,'04_disagreement_uncertainty','Crossed dependence changes the personalization comparison','18,876 paired trials / 211 IDs / 252 videos; 1,200 bootstrap draws','Expected labels have +2.01 percentage-point disagreement versus default on identical rows; crossed interval includes zero.','Associational comparison, not a randomized personalization effect. Percentile crossed bootstrap is approximate.')
    raw=pd.read_csv(ROOT/'data/labels_train.csv',na_values=['TESTSUBJECT']);pairs=raw[raw.rating_valence.between(1,9)&raw.rating_arousal.between(1,9)].copy()
    fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for ax,cohort in zip(axs.flat,[None,1,2,3,4,5]):
        subset=pairs if cohort is None else pairs[pairs.cohort.eq(cohort)]
        h,_,_=np.histogram2d(subset.rating_valence,subset.rating_arousal,bins=np.arange(.5,10,1))
        bv=np.clip(np.floor(subset.rating_valence-.5),0,8).astype(int);ba=np.clip(np.floor(subset.rating_arousal-.5),0,8).astype(int)
        ids=subset.assign(vbin=bv,abin=ba).groupby(['vbin','abin']).participant_id.nunique()
        for (a,b),n in ids.items():
            if n<5:h[a,b]=np.nan
        im=ax.imshow(h.T,origin='lower',extent=(.5,9.5,.5,9.5),norm=LogNorm(vmin=1,vmax=3000),cmap='magma',aspect='equal');ax.set(title=f'{"All" if cohort is None else "Cohort "+str(cohort)} · n={len(subset):,}',xlabel='Valence',ylabel='Arousal',xticks=[1,5,9],yticks=[1,5,9])
    fig.colorbar(im,ax=list(axs.flat),label='Trials per 1-point bin',shrink=.8,pad=.02)
    finish(fig,'05_valence_arousal','Valence–arousal coverage varies with cohort and scale resolution','27,221 valid pairs; bins with <5 contributing IDs masked','Affective space is broad, nonuniform, and influenced by cohort-specific rating formats.','Binned counts are descriptive, not category classifiers or independent observations.')
    video=load('video_heterogeneity_internal');v=video[(video.IDs>=10)&(video.subjective_IDs>=10)]
    fig,ax=plt.subplots(1,2,figsize=(11,4));sc=ax[0].scatter(v.valence_sd,v.arousal_sd,c=v.entropy_bits,cmap='viridis',s=22,alpha=.8);ax[0].set(xlabel='Within-video valence SD',ylabel='Within-video arousal SD');fig.colorbar(sc,ax=ax[0],label='First-report entropy (bits)')
    ax[1].hist(v.entropy_bits,bins=18,color=COLORS[0]);ax[1].set(xlabel='First-report entropy (maximum log₂12 ≈ 3.58)',ylabel='Videos')
    finish(fig,'06_within_video_variability','The same video supports diverse ratings and categorical reports',f'{len(v)} videos with ≥10 rating/reporting IDs','Stimulus structure coexists with substantial person/trial variability.','Exposure is personalized; entropy depends on sample size and reporting coverage; this is not neural predictability.')
    var=json.loads((BASE/'variance_results.json').read_text());fig,ax=plt.subplots(1,2,figsize=(12,4))
    for j,target in enumerate(['valence','arousal']):
        fits=var['descriptive'][target]['in_sample_R2'];ax[0].bar(np.arange(4)+(j-.5)*.34,[fits[k] for k in ['theme','video','participant','participant_video']],.34,label=target)
        fit=var['REML'][target]['crossed_ID_video'];values=fit['variance_fraction'];ci=fit['uncertainty']['fraction_95'];names=['participant_id','video','residual']
        ax[1].errorbar(np.arange(3)+(j-.5)*.15,[values[k] for k in names],yerr=np.array([[values[k]-ci[k][0] for k in names],[ci[k][1]-values[k] for k in names]]).clip(min=0),fmt='o',label=target)
    ax[0].set(xticks=range(4),xticklabels=['Theme','Video','ID','ID + video'],ylabel='Descriptive in-sample explained SS fraction',ylim=(0,1));ax[0].legend(frameon=False)
    ax[1].set(xticks=range(3),xticklabels=['ID intercept','Video intercept','Residual'],ylabel='Crossed REML variance fraction',ylim=(0,1));ax[1].legend(frameon=False)
    finish(fig,'07_variance_components','Video and participant structure differ between valence and arousal','27,221 pairs / 317 IDs / 252 videos; fixed-cohort Gaussian crossed model','Arousal has more participant-associated variation; valence is more stimulus structured.','Left: in-sample sums of squares, not causal variance. Right: model-based Gaussian bootstrap, not robust confidence guarantees.')
    themes=load('theme_heterogeneity');themes=themes[themes.IDs>=10].nlargest(15,'arousal_sd').sort_values('arousal_sd')
    fig,ax=plt.subplots(figsize=(10,6));ax.barh(themes.video_theme,themes.arousal_sd,color=COLORS[1]);ax.set(xlabel='Within-theme arousal SD',xlim=(0,4))
    finish(fig,'08_theme_heterogeneity','High-dispersion themes are not single emotional states',f'Top 15 of {len(load("theme_heterogeneity"))} observed themes; ≥10 IDs per displayed theme','Theme identities pool heterogeneous experiences; useful for stratified annotation analysis.','Outcome-based descriptive ranking only; never used to choose participants, model features or evaluation stimuli.')
    gran=load('rating_granularity');dem=load('demographics');gender=load('gender_coverage')
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for i,target in enumerate(['valence','arousal']):
        z=gran[gran.target.eq(target)];ax[0].bar(np.arange(5)+(i-.5)*.35,z.integer_fraction*100,.35,label=target)
    ax[0].set(xticks=range(5),xticklabels=range(1,6),xlabel='Cohort',ylabel='Exactly integer ratings (%)');ax[0].legend(frameon=False)
    known=gender[gender.gender.isin(['Female','Male'])].pivot(index='cohort',columns='gender',values='IDs').fillna(0)
    fraction=known.div(known.sum(axis=1),axis=0)*100
    ax[1].bar(np.arange(5),fraction.Female,color=COLORS[1],label='Female');ax[1].bar(np.arange(5),fraction.Male,bottom=fraction.Female,color=COLORS[0],label='Male')
    ax[1].set(xticks=range(5),xticklabels=range(1,6),xlabel='Cohort',ylabel='Known gender entries (%)',ylim=(0,105));ax[1].legend(frameon=False)
    ax[2].errorbar(dem.cohort,dem.age_mean,yerr=dem.age_sd,fmt='o',color=COLORS[3]);ax[2].set(xlabel='Cohort',ylabel='Age, mean ± SD (years)',ylim=(15,75))
    finish(fig,'09_cohort_protocol','Measurement format and demographics are entangled with cohort','27,221 rating pairs; 353 nonmissing age and 353 gender records','Rating granularity, demographic composition and protocols cannot be interpreted as isolated effects.','Age bars are SD, not confidence intervals. No causal gender, age or protocol inference; demographic and rating denominators differ.')
    sel=result['selection'];fig,ax=plt.subplots(1,2,figsize=(12,4));r=sel['reasons'];order=['fully_matched','metadata_session_absent','event_absent_in_existing_session','incomplete_key','partial_or_outside_event']
    ax[0].barh([x.replace('_',' ') for x in order],[r.get(x,0) for x in order],color=[COLORS[0],*([COLORS[3]]*4)]);ax[0].set(xlabel='Annotation rows with rating pairs')
    rr=sel['cohort_retention'];ax[1].bar([str(k) for k in rr],[v*100 for v in rr.values()],color=COLORS);ax[1].set(xlabel='Cohort',ylabel='Fully matched / rating-pair rows (%)',ylim=(0,105))
    finish(fig,'10_matching_selection','Recording matching retains cohorts very unevenly','27,221 rating pairs: 20,190 fully matched / 7,031 unmatched','Separate missing sessions, absent events and incomplete/partial keys; avoid arbitrary recovery.','Metadata matching is not waveform/window quality. Similar global target means do not establish random missingness.')
    coverage=load('rest_coverage');fig,ax=plt.subplots(1,2,figsize=(12,4))
    for i,task in enumerate(['emotion','rest','artefact']):ax[0].bar(np.arange(5)+(i-1)*.25,coverage[task],.25,label=task)
    ax[0].set(xticks=range(5),xticklabels=range(1,6),xlabel='Known cohort',ylabel='Declared task segments');ax[0].legend(frameon=False)
    decl=load('modality_declarations');z=decl[decl.task.eq('emotion-video')].pivot(index='cohort',columns='modality',values='record_maps')
    im=ax[1].imshow(z,aspect='auto',cmap='Blues');ax[1].set(yticks=range(len(z)),yticklabels=z.index.astype(int),xticks=range(len(z.columns)),xticklabels=z.columns,ylabel='Known cohort');fig.colorbar(im,ax=ax[1],label='Emotion-video record maps')
    finish(fig,'11_modality_feasibility','Channel declarations are uniform; waveform quality remains untested','596 session JSONs / 1,409 maps; one session has unknown cohort','Every map declares 62 EEG + ECG + GSR + respiration channels at nominal 1 kHz.','No population waveform analysis. ECG mV, GSR µV and respiration AU declarations are not validated physiological scaling.')
    seg=load('segments_internal');fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].bar(coverage.cohort.astype(int).astype(str),coverage.rest/coverage.sessions*100,color=COLORS);ax[0].set(xlabel='Known cohort',ylabel='Sessions with declared resting state (%)',ylim=(0,105))
    tasks=['resting-state','artefact','emotion-video'];ax[1].boxplot([seg.loc[seg.task.eq(t),'duration_s']/60 for t in tasks],tick_labels=['Rest','Artefact','Emotion'],showfliers=False);ax[1].set(ylabel='Segment duration (minutes)')
    finish(fig,'12_rest_and_duration','Rest availability is high, but the released tasks vary in duration','590/596 sessions declare both emotion and rest; 1,409 segments total','Rest calibration is structurally feasible across most sessions.','Declaration is not usable/pre-video rest or consistent normalization benefit; boxes omit outliers for legibility.')
    sess=load('sessions_internal');days=sess.groupby('participant_id').day.nunique().value_counts().sort_index()
    overlap=load('cohort_stimulus_overlap').pivot(index='cohort_a',columns='cohort_b',values='jaccard')
    fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].bar(days.index.astype(str),days.values,color=COLORS[0]);ax[0].set(xlabel='Available metadata session days per ID',ylabel='Participant IDs')
    im=ax[1].imshow(overlap,vmin=0,vmax=1,cmap='viridis');ax[1].set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),xlabel='Cohort',ylabel='Cohort');fig.colorbar(im,ax=ax[1],label='Observed-video Jaccard overlap')
    finish(fig,'13_design_dependence','Repeated sessions do not imply repeated-video reliability data','354 metadata IDs; 317 rated IDs; 252 stimuli','Only 35 ID/video cells have multiple rated rows; cross-day repeats are insufficient for test–retest inference.','ID linkage across cohorts unknown. Stimulus overlap is presence/absence, not balanced exposure or person independence.')
    selected=load('selection_observable_distributions');sensitivity=json.loads((BASE/'sensitivity_results.json').read_text())
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for i,matched in enumerate([True,False]):
        z=selected[selected.matched.eq(matched)].sort_values('cohort');weights=z.n/z.n.sum()*100
        ax[0].bar(np.arange(5)+(i-.5)*.35,weights,.35,label='Matched' if matched else 'Unmatched')
    ax[0].set(xticks=range(5),xticklabels=range(1,6),xlabel='Cohort',ylabel='Share of comparison group (%)');ax[0].legend(frameon=False)
    for i,target in enumerate(['valence','arousal']):
        pooled=result['selection'][target]['difference'];shared=sensitivity['selection_standardized_on_overlap'][target]
        ax[1].bar(np.arange(2)+(i-.5)*.35,[pooled,shared['matched_standardized_mean']-shared['unmatched_standardized_mean']],.35,label=target)
    ax[1].axhline(0,color='gray',lw=.8);ax[1].set(xticks=[0,1],xticklabels=['All pairs\nn=27,221','Supported cells\nn=19,679'],ylabel='Matched minus unmatched mean (1–9 units)');ax[1].legend(frameon=False)
    finish(fig,'14_selection_observables','Pooled mean balance does not establish comparable recording populations','27,221 pairs; common-weight sensitivity: 525 cohort×video cells / 19,679 rows','Cohort composition differs, and the common-support arousal contrast differs from the pooled one.','Different estimands/populations, not a causal correction. Supported cells require ≥5 IDs in each group; no missing signals are recovered.')
    fig,ax=plt.subplots(1,2,figsize=(12,4));ax[0].bar(['Valid GSR','Calibration-domain failure','Source-flat failure'],[275,97,67],color=[COLORS[1],COLORS[3],COLORS[4]]);ax[0].set(ylabel='Pilot trial windows');ax[0].tick_params(axis='x',rotation=20)
    m=pd.read_csv(ROOT/'reports/phase4b/evaluation/metrics.csv');m=m[m.target.eq('arousal')&m.panel.eq('core')&m.method.eq('fixed')].set_index('recipe')
    names=['mean','stimulus','stim_resp','stim_eeg','stim_core'];ax[1].barh(names,m.loc[names,'mae'],color=[COLORS[4],COLORS[0],COLORS[1],COLORS[3],COLORS[3]]);ax[1].axvline(m.loc['stimulus','mae'],color='gray',ls='--');ax[1].set(xlabel='Arousal MAE · training-only engineering LOPO',xlim=(0,2))
    finish(fig,'15_pilot_limits','Technical extraction does not demonstrate emotion decoding','Pilot GSR: 439 windows / 10 IDs; models: 190 rows / 5 frozen training IDs','164 GSR failures are unrecovered; compact fusion does not beat the stimulus reference.','Pilot is selected, not representative. No release-wide waveform quality estimate or reserved model score is claimed.')
    (OUT/'captions.json').write_text(json.dumps(captions,indent=2)+'\n')
    lines=['# Aggregate figure atlas','', 'All figures are computed from observed results. New emotion/demographic cells with fewer than five contributing IDs are masked; no participant-level trace is plotted.','']
    for r in captions:
        lines += [f'## {r["id"]}: {r["title"]}','',f'![{r["title"]}]({r["id"]}.png)','',f'**Denominator:** {r["denominator"]}.',f'**Interpretation:** {r["interpretation"]}',f'**Limitations:** {r["limitations"]}','']
    (OUT/'README.md').write_text('\n'.join(lines))
    for f in OUT.iterdir():f.chmod(0o600)
    print('Wrote 15 aggregate PNG/PDF figure pairs and caption atlas.')


if __name__=='__main__':run()
