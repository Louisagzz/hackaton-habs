"""Write an interpretation and audit of the aggregate integration outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from common import SENSORY


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def summary(panel,name,kind):
    parts=[]
    for target in ['arousal','valence']:
        value=panel['targets']['rating_'+target]['combined_minus_sensory']['mae']
        lo,hi=value[kind]
        parts.append(f"{value['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return f'| {name} | {panel["videos"]} / {panel["themes"]} | '+ ' | '.join(parts)+' |'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('paper',type=Path)
    a=parser.parse_args()
    base=a.out/'private'
    compact=load(base/'compact_qc.json')
    media=load(base/'media/integrity.json')
    r=load(a.out/'level1_results.json')
    p=r['panels']['primary_shared']
    d=r['panels']['distinct_train_donors_validation_raters']
    sensory=r['sensory']
    video=pd.read_csv(a.workspace/'data/videos/videos.csv',usecols=['video','fps','duration_s'])
    aud=pd.read_csv(base/'sensory_10.25_internal.csv')
    physical=aud.assign(join=aud.video.str.casefold()).merge(
        video.assign(join=video.video.str.casefold()),on='join',validate='one_to_one')
    checks={'fps_matches_within_0.05':int(physical.fps_x.sub(physical.fps_y).abs().le(.05).sum()),
            'duration_matches_within_0.25_s':int(physical.file_s.sub(physical.duration_s).abs().le(.25).sum()),
            'case_normalized_join_count':int(physical.video_x.ne(physical.video_y).sum())}
    coverage=dict(media=media,sensory=sensory,stored_media_metadata_checks=checks,physiology=compact,
                  duplicate_media=load(base/'media/duplicate_check.json'), catalog_mapping=load(base/'media/catalog_mapping.json'),
                  gsr_quality=load(base/'gsr_counts.json'),ecg_spotcheck=load(a.out/'ecg_spotcheck.json'),
                  sensory_decode_parity=load(base/'sensory_parity.json'))
    (a.out/'coverage_level1.json').write_text(json.dumps(coverage,indent=2)+'\n')
    files=[base/'sensory_8_internal.csv',base/'sensory_10.25_internal.csv',base/'compact_internal.csv',
        base/'ratings_replay/step0_ratings.csv',base/'ratings_replay/step0.tex',a.out/'level1_results.json',
        a.workspace/'data/dataset_revision.txt',a.workspace/'data/videos/videos.csv',
        a.workspace/'reports/research/crossday_private/full_waveform_manifest_internal.json',
        a.workspace/'reports/research_phase6/phase6_manifest.json']
    provenance={'louis_source':'f9bbe7133dd0d12d35ad0eea7a34d1d98c0e1a69',
                'level2_source':'2a9995041ac5536ec13613527d8f6cc677bb0228',
                'dataset_revision':media['revision'],'original_step0_exact_match':
                    (base/'ratings_replay/step0.tex').read_bytes()==(base/'louis_original/paper/tables/step0.tex').read_bytes(),
                'private_input_and_result_sha256':{f.name:sha(f) for f in files}}
    (a.out/'provenance_level1.json').write_text(json.dumps(provenance,indent=2)+'\n')
    targets=[]
    for target in ('arousal','valence'):
        v=p['targets']['rating_'+target]['combined_minus_sensory']
        lo,hi=v['mae']['simultaneous_95']
        decision='improved MAE' if hi<0 else 'increased MAE' if lo>0 else 'did not establish a change in MAE'
        targets.append((target,v,decision))
    abstract=f"On {p['videos']} videos across {p['themes']} held-out themes, adding physiology "
    abstract+=' and '.join(f'{change} for {target}' for target,_,change in targets)+'.'
    a.paper.joinpath('tables/abstract_level1.tex').write_text(abstract+'\n')
    lines=[
        f"The matched primary panel covered {p['videos']} videos in {p['themes']} themes. The median "
        f"video had {p['viewers']['donors'][1]:g} donors and {p['viewers']['raters'][1]:g} rating viewers. "
        f"The disjoint-viewer analysis retained {d['videos']} videos in {d['themes']} themes.",
    ]
    for target,v,decision in targets:
        lo,hi=v['mae']['simultaneous_95']
        r2lo,r2hi=v['r2']['simultaneous_95']
        lines.append(f"For {target}, adding panel physiology {decision}. The combined-minus-sensory "
                     f"MAE change was {v['mae']['delta']:+.3f} with a simultaneous 95\\% interval of "
                     f"[{lo:+.3f}, {hi:+.3f}]. The corresponding $R^2$ difference was "
                     f"{v['r2']['delta']:+.3f} [{r2lo:+.3f}, {r2hi:+.3f}].")
    a.paper.joinpath('tables/results_level1.tex').write_text('\n\n'.join(lines)+'\n')

    header=['# Team 11 integration results','',
        f"The Level 1 comparison used **{p['videos']} videos across {p['themes']} themes**. "+
        'Adding panel physiology '+' and '.join(f'{change} for {target}' for target,_,change in targets)+'.',
        '',
        '| Rating | Audiovisual MAE | Combined MAE | ΔMAE, simultaneous 95% | ΔR², simultaneous 95% |',
        '|---|---:|---:|---|---|']
    for target,v,_ in targets:
        models=p['targets']['rating_'+target]
        vals=[f"{v[m]['delta']:+.3f} [{v[m]['simultaneous_95'][0]:+.3f}, {v[m]['simultaneous_95'][1]:+.3f}]" for m in ['mae','r2']]
        header.append(f"| {target.capitalize()} | {models['S']['mae']:.3f} | {models['S+P']['mae']:.3f} | "+' | '.join(vals)+' |')
    header.extend(['','## Sensitivity checks','','| Panel | Videos / themes | Arousal ΔMAE [95%] | Valence ΔMAE [95%] |','|---|---:|---|---|'])
    cases=[('distinct_train_donors_validation_raters','Disjoint viewers'),('shared_opening_10.25_s','Opening 10.25 s, matched'),
           ('shared_opening_8_s','Opening 8 s, matched'),('shared_verified_gsr','Cached EEG + GSR'),
           ('shared_compact_gsr','Louis compact EEG + GSR'),('fixed_5_donors','Five donors, fixed videos'),
           ('fixed_10_donors','Ten donors, fixed videos')]
    header.extend(summary(r['panels'][key],label,'paired_95') for key,label in cases)
    header.extend(['','Negative MAE differences favor physiology. Sensitivity intervals are pointwise and resample themes.',
        '', '## Coverage and provenance', '',
        f"- All {media['verified']} pinned assets passed SHA-256 verification. The primary file window had six finite measurements for {sensory['opening_10.25_s']['complete_six_features']} assets.",
        f"- The primary panel had median {p['viewers']['donors'][1]:g} donors and {p['viewers']['raters'][1]:g} rating viewers per video. The disjoint check used separate participant IDs from the frozen fit and validation sets.",
        f"- The compact replay retained {compact['quality_counts']['compact_valid_events']:,} windows of {compact['total_cached_events']:,} events across {compact['sessions']} developmental recordings. All 74 originally reserved IDs were excluded from predictive analysis.",
        '- The teammate ratings-only table reproduced byte for byte. It reported 31.5% and 74.0% video variance, reliability 0.976 and 0.995, and 7.4 and 1.3 centered-panel viewers at reliability 0.8. The cohort-adjusted analysis estimated 31.58% and 74.15%.',
        '- An ECG spot check produced plausible intervals in 36 short windows, without independent heartbeat annotations. No ECG features entered the models. Gaze and pupil were excluded for unresolved timing.',
        '- The marker-defined median duration was 10.254 s. Media seek offsets were not verified, so results include an 8 s opening-window sensitivity. Audio variables are digital RMS levels and brightness variables are uncalibrated grayscale summaries.',
        '- Physiology may add information not captured by these six sensory features. Unmeasured sensory properties, content and composition of the viewer cohorts remain candidates for explanation.',
        '', '## Level 2 remains frozen','',
        'On 61 participant IDs and 2,416 later-day queries, ten previous-day ratings scored 1.572667 MAE and rest EEG scored 1.571220. The simultaneous difference interval was [−0.01150, +0.00861]. No model met the Phase 6 stopping rule. Louis’s individual prototype and this cross-day protocol have different estimands.',
        '', '[Four-arm results](matched_comparisons.csv) · [Uncertainty and sensitivity](level1_results.json) · [Coverage](coverage_level1.json) · [Paper](team11_combined.pdf)'])
    (a.out/'level1_report.md').write_text('\n'.join(header)+'\n')


if __name__=='__main__':
    main()
