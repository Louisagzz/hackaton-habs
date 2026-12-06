"""Run Louis's regional EEG summary on the audited trial windows and original BDFs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyedflib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'shared/features')]
from trial_physiology import EEG, brain
from pilot import audit_header, marker_index
from signals import sample_window, quality, usable

COLS = ['participant_id', 'day', 'cohort', 'start_marker', 'video', 'source_bdf',
        'source_record_map', 'source_metadata', 'event_uid', 'window_valid', 'window_relative_start_s',
        'window_relative_end_s', 'timing_reason', 'quality_reasons', 'rest_baseline_prevideo',
        'available_resp', 'available_gsr', 'available_eeg']


def contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Input outside corpus')
    return path


def run_session(job):
    data, rows, end_codes = job
    first = rows.iloc[0]
    paths = [contained(data, first[k]) for k in ('source_bdf', 'source_record_map', 'source_metadata')]
    bdf, sidecar, meta = paths
    mm = json.loads(meta.read_text())['dataset_export']['segments']['emotion-video']
    mapping = json.loads(sidecar.read_text())
    out, qc = [], Counter()
    with pyedflib.EdfReader(str(bdf)) as reader:
        _, channels = audit_header(reader, bdf, mapping, mm, {})
        eeg = {c['name'].lower(): c for c in channels if c['header_ok'] and c['modality']=='EEG'
               and c['map_unit']=='uV' and c['name'].lower() in EEG}
        if set(eeg) != set(EEG):
            qc['missing_compact_eeg_channels'] = len(rows)
            return out, qc
        rates = {c['fs'] for c in eeg.values()}
        if len(rates) != 1:
            qc['heterogeneous_eeg_rate'] = len(rows)
            return out, qc
        fs = rates.pop()
        qc['records_at_' + str(float(fs)) + '_hz'] += 1
        times, _, texts = reader.readAnnotations()
        marks = marker_index(times, texts)
        keys = ['participant_id','day','start_marker','video']
        if rows.duplicated(keys, keep=False).any():
            duplicate = rows.duplicated(keys, keep=False)
            qc['ambiguous_event_key'] += int(duplicate.sum())
            rows = rows[~duplicate]
        for row in rows.itertuples(index=False):
            if not row.window_valid or not row.rest_baseline_prevideo:
                qc['cached_ineligible_window'] += 1
                continue
            start = marks.get(int(row.start_marker), [])
            end = marks.get(end_codes.get(int(row.start_marker)), [])
            if (len(start) != 1 or len(end) != 1 or
                    abs(start[0]+1 - row.window_relative_start_s)>1.e-6 or
                    abs(start[0]+9 - row.window_relative_end_s)>1.e-6 or end[0]<row.window_relative_end_s):
                qc['marker_recheck_failed'] += 1
                continue
            wave = []
            try:
                for name in EEG:
                    c = eeg[name]
                    i = c['index']
                    a,b = sample_window(row.window_relative_start_s,row.window_relative_end_s,fs,[c['valid']])
                    digital = reader.readSignal(i, start=a, n=b-a, digital=True)
                    lo,hi = reader.getDigitalMinimum(i),reader.getDigitalMaximum(i)
                    if len(digital)!=b-a:
                        raise ValueError('truncated compact window')
                    x0,x1 = reader.getPhysicalMinimum(i),reader.getPhysicalMaximum(i)
                    physical=(digital-lo)*((x1-x0)/(hi-lo))+x0
                    if not usable(quality(physical,digital,lo,hi)):
                        raise ValueError('digital QC')
                    wave.append(physical)
            except ValueError:
                qc['compact_signal_qc_or_truncation'] += 1
                continue
            features = brain(np.vstack(wave), EEG, fs, 0, len(wave[0]))
            if not np.isfinite(list(features.values())).all():
                qc['nonfinite_compact_eeg'] += 1
                continue
            out.append({'event_uid':row.event_uid,'trial_marker_duration':end[0]-start[0],**features})
            qc['compact_valid_events'] += 1
    return out, qc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    data = (args.workspace/'data').resolve()
    reports=args.workspace/'reports'
    private=reports/'research/crossday_private'
    m=json.loads((private/'full_waveform_manifest_internal.json').read_text())
    if m['revision'] != (data/'dataset_revision.txt').read_text().strip():
        raise ValueError('Manifest release differs')
    allowed={
        (r['participant_id'],int(r['day'])) for r in m['participants'] if r['split'] in {'train','validation'}
    }
    assert len(allowed)==226
    sizes={r['path']:r['size'] for r in m['files']}
    ends=pd.read_csv(data/'markers.csv').set_index('Start Marker')['End Marker'].to_dict()
    chunks=pd.read_csv(private/'full_extraction/event_features_internal.csv',usecols=COLS,chunksize=6000)
    events=pd.concat(c[[key in allowed for key in zip(c.participant_id,c.day)]] for c in chunks)
    if not events.event_uid.is_unique:
        raise ValueError('Nonunique event identifiers')
    for relative in set(events.source_bdf)|set(events.source_record_map)|set(events.source_metadata):
        if contained(data,relative).stat().st_size != sizes.get(relative):
            raise ValueError('Recording or sidecar size differs from pinned manifest')
    jobs=[(data,r,ends) for _,r in events.groupby('source_bdf')]
    if len(jobs)!=226:
        raise ValueError('Expected complete development recording inventory')
    data_out,qc=[],Counter()
    with ProcessPoolExecutor(max_workers=4) as executor:
        for i,(rows,stats) in enumerate(executor.map(run_session,jobs),1):
            data_out.extend(rows)
            qc.update(stats)
            if i%50==0:
                print(f'Sessions complete: {i}',flush=True)
    table=pd.DataFrame(data_out)
    assert table.event_uid.is_unique
    args.output.mkdir(parents=True,exist_ok=True)
    table.to_csv(args.output/'compact_internal.csv',index=False)
    duration=table.trial_marker_duration
    stats={'sessions':len(jobs),'development_ids':events.participant_id.nunique(),
           'total_cached_events':len(events),'quality_counts':dict(qc),
           'cached_timing_reasons':events.timing_reason.value_counts().to_dict(),
           'cached_gsr_available':int(events.available_gsr.sum()),
           'cached_resp_available':int(events.available_resp.sum()),
           'marker_duration_quantiles_s':[float(duration.quantile(x)) for x in (0,.05,.5,.95,1)]}
    (args.output/'compact_qc.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
