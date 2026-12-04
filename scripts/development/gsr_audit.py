"""Target-value-blind audit of unconverted PREPROCESSED GSR pilot samples.

No calibration correction, threshold changes, model fitting or additional data.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyedflib

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/features'))
sys.path.insert(0,str(ROOT/'scripts/eda'))
from signals import sample_window,quality,usable,uV_to_uS
from pilot import mapped_channels
from population import write_json


def decoder_equation(digital,physical_min,physical_max,digital_min,digital_max):
    return physical_min+(np.asarray(digital,dtype=float)-digital_min)*(physical_max-physical_min)/(digital_max-digital_min)


def diagnose(reader,index,start,end,valid,base):
    fs=reader.getSampleFrequency(index);a,b=sample_window(start,end,fs,[valid])
    raw=reader.readSignal(index,a,b-a);digital=reader.readSignal(index,a,b-a,digital=True)
    converted=uV_to_uS(raw)
    low,high=reader.getDigitalMinimum(index),reader.getDigitalMaximum(index)
    q=quality(raw,digital,low,high)
    clipping=float(np.mean((raw < -2.14e6)|(raw > 2.00199e6)))
    corrected=decoder_equation(digital,reader.getPhysicalMinimum(index),reader.getPhysicalMaximum(index),low,high)
    derivative=np.diff(raw)*fs
    reason='raw_quality' if not usable(q) else 'calibration_clipping' if clipping>.01 else 'flat_conductance' if np.std(converted)<1e-6 else 'available'
    return {**base,'start_sample':a,'end_sample_exclusive':b,'samples':b-a,**q,
            'raw_min_uv':float(np.min(raw)),'raw_max_uv':float(np.max(raw)),
            'converted_min_us':float(np.min(converted)),'converted_max_us':float(np.max(converted)),
            'converted_median_us':float(np.median(converted)),'converted_std_us':float(np.std(converted)),
            'outside_calibration_fraction':clipping,'near_negative_2p147m_fraction':float(np.mean(np.abs(raw+2147483.648)<2.)),
            'digital_window_min':int(np.min(digital)),'digital_window_max':int(np.max(digital)),
            'unique_digital_codes':len(np.unique(digital)),
            'absolute_derivative_median_uv_s':float(np.median(np.abs(derivative))),
            'absolute_derivative_p99_uv_s':float(np.percentile(np.abs(derivative),99)),
            'decoder_equation_max_error_uv':float(np.max(np.abs(raw-corrected))),
            'observed_reason':reason,'observed_available':reason=='available'}


def audit():
    os.umask(0o077);out=ROOT/'reports/phase35';out.mkdir(mode=0o700,exist_ok=True);out.chmod(0o700)
    columns=['event_uid','participant_id','day','cohort','source_bdf','source_record_map','source_metadata',
             'window_relative_start_s','window_relative_end_s','eligible_arousal','available_gsr','quality_reasons']
    # No target values are loaded by this investigation.
    table=pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv',usecols=columns)
    table=table[table.eligible_arousal].copy()
    assert len(table)==439 and (~table.available_gsr).sum()==164
    windows=[];records=[]
    for bdf,group in table.groupby('source_bdf',sort=True):
        first=group.iloc[0];meta=json.loads((ROOT/'data'/first.source_metadata).read_text())
        protocol=meta['dataset_export']['protocol']
        for task in ['emotion-video','resting-state']:
            segment=meta['dataset_export']['segments'][task]
            path=(ROOT/'data'/first.source_metadata).parent/segment['file']
            record_map=json.loads(path.with_suffix('.record_map').read_text())
            specs=[x for x in mapped_channels(record_map) if x['modality']=='GSR']
            if len(specs)!=1:raise ValueError('ambiguous_GSR_channel')
            spec=specs[0];index=spec['index']
            provenance=record_map['export_provenance']['bdf+']['channels'][index]
            if provenance['source_label']!='GSR':raise ValueError('GSR_provenance_identity_mismatch')
            with pyedflib.EdfReader(str(path)) as reader:
                if reader.getLabel(index).strip()!='GSR' or reader.getPhysicalDimension(index).strip()!='uV' or spec['map_unit']!='uV':
                    raise ValueError('GSR_name_or_units_mismatch')
                valid=min(int(record_map['TotalSamples']),int(segment['n_samples']),int(reader.getNSamples()[index]))
                base={'participant_id':first.participant_id,'day':int(first.day),'cohort':int(first.cohort),'protocol':protocol,'task':task}
                source_span=provenance['source_max']-provenance['source_min']
                records.append({**base,'path':str(path.relative_to(ROOT/'data')),'channel_index':index,
                    'physical_min_uv':reader.getPhysicalMinimum(index),'physical_max_uv':reader.getPhysicalMaximum(index),
                    'digital_min':reader.getDigitalMinimum(index),'digital_max':reader.getDigitalMaximum(index),
                    'source_min_uv':provenance['source_min'],'source_max_uv':provenance['source_max'],
                    'prepared_min_uv':provenance['prepared_min'],'prepared_max_uv':provenance['prepared_max'],
                    'source_span_uv':source_span,'source_effectively_flat':source_span<=1e-6,
                    'source_range_unchanged_before_BDF':provenance['source_min']==provenance['prepared_min'] and provenance['source_max']==provenance['prepared_max'],
                    'source_entirely_outside_calibration':provenance['source_max'] < -2.14e6 or provenance['source_min']>2.00199e6,
                    'map_fs':spec['nominal_fs'],'header_fs':reader.getSampleFrequency(index),'valid_samples':valid})
                if task=='resting-state':
                    windows.append(diagnose(reader,index,5.,25.,valid,{**base,'context':'rest_5_25s','event_uid':None,'original_available':None}))
                else:
                    for row in group.itertuples():
                        windows.append(diagnose(reader,index,row.window_relative_start_s,row.window_relative_end_s,valid,
                            {**base,'context':'trial_onset_1_9s','event_uid':row.event_uid,'original_available':bool(row.available_gsr)}))
    windows=pd.DataFrame(windows);records=pd.DataFrame(records)
    trials=windows[windows.context.eq('trial_onset_1_9s')].copy()
    assert trials.event_uid.nunique()==439 and trials.original_available.eq(trials.observed_available).all()
    failures=trials[~trials.observed_available]
    assert len(failures)==164
    trials=trials.merge(records[['participant_id','day','task','source_effectively_flat','source_entirely_outside_calibration']],on=['participant_id','day','task'],validate='many_to_one')
    windows.to_csv(out/'gsr_windows_internal.csv',index=False)
    records.to_csv(out/'gsr_record_provenance_internal.csv',index=False)
    failures.to_csv(out/'gsr_all_164_failures_internal.csv',index=False)
    coverage=trials.groupby('cohort').agg(windows=('event_uid','size'),available=('observed_available','sum'),
        near_negative_limit_windows=('near_negative_2p147m_fraction',lambda x:int(x.gt(.99).sum())),
        calibration_clipped_windows=('outside_calibration_fraction',lambda x:int(x.gt(.01).sum())),
        raw_flat_windows=('flat_fraction',lambda x:int(x.ge(.99).sum()))).reset_index()
    coverage.to_csv(out/'gsr_cohort_diagnostics.csv',index=False)
    trials.groupby('protocol').agg(windows=('event_uid','size'),available=('observed_available','sum'),
        IDs=('participant_id','nunique')).reset_index().to_csv(out/'gsr_protocol_diagnostics.csv',index=False)
    rest=windows[windows.context.eq('rest_5_25s')]
    failed_sessions=set(zip(failures.participant_id,failures.day))
    failed_rest_sessions=set(zip(rest.loc[~rest.observed_available,'participant_id'],rest.loc[~rest.observed_available,'day']))
    stats={'trial_windows_audited':len(trials),'failed_windows_reproduced':len(failures),
        'failure_reasons':failures.observed_reason.value_counts().to_dict(),
        'available_windows':int(trials.observed_available.sum()),'calibration_mode':'original_conservative_unchanged',
        'recovered_windows':0,'calibration_correction_supported':False,
        'failed_sessions':len(failed_sessions),'failed_rest_sessions':len(failed_rest_sessions),
        'failed_sessions_with_failed_rest':len(failed_sessions & failed_rest_sessions),
        'rest_windows_available':int(rest.observed_available.sum()),
        'BDF_GSR_records':len(records),'source_ranges_preserved_records':int(records.source_range_unchanged_before_BDF.sum()),
        'effectively_flat_source_records':int(records.source_effectively_flat.sum()),
        'source_outside_calibration_records':int(records.source_entirely_outside_calibration.sum()),
        'max_decoder_error_uv':float(windows.decoder_equation_max_error_uv.max()),
        'failure_windows_near_negative_limit_gt99pct':int(failures.near_negative_2p147m_fraction.gt(.99).sum()),
        'failure_windows_with_rail_hits':int(failures.rail_fraction.gt(0).sum()),
        'failure_raw_median_uv_range':[float(failures['median'].min()),float(failures['median'].max())],
        'failure_raw_derivative_p99_uv_s_range':[float(failures.absolute_derivative_p99_uv_s.min()),float(failures.absolute_derivative_p99_uv_s.max())],
        'cohort_coverage':coverage.to_dict('records'),
        'input_selection':'All 439 arousal-eligible pilot windows; no target values loaded; 164 original failures reproduced',
        'interpretation':'Upstream/prepared signal defects and calibration-domain mismatch; acquisition versus upstream preprocessing/export origin not identifiable without original data and organizer specifications.'}
    write_json(out/'gsr_summary_internal.json',stats)
    plot_diagnostics(trials,coverage,out)
    print(f'GSR audit: all {len(failures)} failures reproduced; {len(failed_sessions)} affected sessions; {int(rest.observed_available.sum())}/10 rest windows usable; no supported calibration recovery.')


def plot_diagnostics(trials,coverage,out):
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    edges=np.linspace(trials['median'].min(),trials['median'].max(),31)
    for flag,label in [(True,'Available'),(False,'Rejected')]:
        values=trials.loc[trials.observed_available.eq(flag),'median']
        axes[0].hist(values,bins=edges,alpha=.6,label=f'{label} n={len(values)}')
    axes[0].axvline(-2.14e6,linestyle='--',color='black');axes[0].set(xlabel='Unconverted GSR median (uV)',ylabel='Trial windows',title='Calibration-domain failure');axes[0].legend(fontsize=8)
    axes[1].bar(coverage.cohort.astype(str),coverage.available/coverage.windows)
    for i,row in enumerate(coverage.itertuples()):axes[1].text(i,row.available/row.windows+.015,f'{row.available}/{row.windows}',ha='center',fontsize=8)
    axes[1].set(xlabel='Cohort (two pilot IDs each)',ylabel='Available fraction',ylim=(0,1.13),title='Missingness is cohort/session dependent')
    for flag,label in [(True,'Available'),(False,'Rejected')]:
        values=trials.loc[trials.observed_available.eq(flag),'absolute_derivative_p99_uv_s']
        axes[2].hist(np.log10(values.clip(lower=1e-12)),bins=25,alpha=.6,label=label)
    axes[2].set(xlabel='log10 p99 |derivative| (uV/s; floor 1e-12)',title='Flatness and transient structure');axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'gsr_diagnostics.png',dpi=220);fig.savefig(out/'gsr_diagnostics.pdf');plt.close(fig)


if __name__=='__main__':audit()
