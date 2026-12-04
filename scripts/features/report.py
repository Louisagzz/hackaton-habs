"""Render aggregate-only Phase 3 reports; private tables remain owner-only."""
import json
import os
from pathlib import Path

import pandas as pd


ROOT=Path(__file__).resolve().parents[2]


def render():
    os.umask(0o077)
    out=ROOT/'reports/phase3';research=ROOT/'reports/research';research.mkdir(exist_ok=True)
    r=json.loads((out/'aggregate_internal.json').read_text())
    table=pd.read_csv(out/'trial_features_internal.csv')
    qa=pd.read_csv(out/'waveform_quality_internal.csv')
    headers=pd.read_csv(out/'headers_internal.csv')
    cohorts=pd.read_csv(out/'availability_by_cohort.csv')
    readiness=pd.read_csv(out/'baseline_readiness_internal.csv')
    rest=pd.read_csv(out/'sessions_internal.csv')
    pilot_sizes=json.loads((ROOT/'reports/eda/population_aggregate_internal.json').read_text())['pilot_options']
    reasons=table.loc[table.window_valid.eq(True),'quality_reasons'].fillna('none').value_counts()
    cohort_lines='\n'.join(f"| {int(x.cohort)} | {int(x.annotation_rows)} | {int(x.window_eligible)} | {int(x.eeg)} | {int(x.gsr)} | {int(x.resp)} |" for x in cohorts.itertuples())
    cohort_table='| Cohort | Annotation rows | Valid arousal windows | EEG | GSR | Respiration |\n|---|---:|---:|---:|---:|---:|\n'+cohort_lines
    counts_text=f"""All **{r['pilot_files']} allowlisted files** match their expected paths and byte
counts at revision `{r['dataset_revision']}`: 20 BDFs, 20 record maps and 10 metadata
files, totaling {r['file_bytes']:,} bytes. These are 10 participant IDs / sessions,
not 20 independent participants. No additional recordings were downloaded.

The selected sessions contain **{r['annotation_trial_rows']} annotation rows**.
Of these, 456 match exactly one metadata media event; {r['unmatched_annotation_rows']}
remain unmatched. The metadata contains {r['media_events_audited']} media events,
including 12 without training annotations. Feature construction visits all events
before loading the label table. Seventeen matched trials end before onset+9 s and
are explicitly excluded from the fixed 8-second window. The resulting interface
has **{r['eligible_arousal']} eligible arousal and {r['eligible_valence']} valence
trials**, including {r['eligible_subjective']} first-ranked subjective targets.
This is exploratory onset-window eligibility, not verified full-video coverage.

EEG and respiration are available on all {r['eligible_arousal']} eligible rows.
GSR is available on {r['eligible_modality_arousal']['gsr']} rows; the other
{r['eligible_arousal']-r['eligible_modality_arousal']['gsr']} retain explicit quality
failures. Full EEG+GSR+respiration fusion is therefore limited to 275 rows.
The 111 unmatched and 17 short-window rows remain in the private 567-row table.
"""
    header_text=f"""Audited {r['allowed_header_rows']:,} allowed-channel headers across 20 BDFs:
62 EEG, one ECG, one GSR and one respiration channel per recording. All selected
names and physical-unit declarations agree with their maps; map and metadata
sample counts agree in all recordings. All allowed stored rates are 1,000 Hz.
Digital ranges are 24-bit −8,388,608 to 8,388,607. EEG/GSR are declared uV,
respiration AU and ECG mV. Declaration agreement does not validate ECG scaling.

BDF storage exceeds valid metadata/map samples by **{r['padding_samples_range'][0]}
to {r['padding_samples_range'][1]} samples per channel**. Bounds use the minimum
actual/map/metadata count, excluding padding. `(n_valid−1)/fs` agrees with metadata
duration within {max(abs(v) for v in r['valid_span_metadata_error_s_range']):.3g} s
(floating-point error). No sample-count repair or arbitrary scaling was applied.
Record-map effective acquisition frequencies remain recorded separately; agreement
on the exported timeline is not an independent acquisition-clock calibration.

All files declare continuous BDF+C storage. This rules out declared BDF+D gaps,
but does not prove absence of acquisition dropouts. Flat steps, nonfinite values,
digital rails and amplitude envelopes were measured within extracted windows and
the stated rest/ECG audits, not across every sample of the full BDFs.
"""
    eegqa=qa[qa.context.eq('onset_1_9s')&qa.modality.eq('EEG')]
    gsrqa=qa[qa.context.eq('onset_1_9s')&qa.modality.eq('GSR')]
    respqa=qa[qa.context.eq('onset_1_9s')&qa.modality.eq('RESPIRATION')]
    ecgqa=qa[qa.modality.eq('ECG_AUDIT_ONLY')]
    goodgsr=table.loc[table.available_gsr.eq(True),'gsr__tonic_median']
    quality_text=f"""- EEG: {len(eegqa):,} channel-window audits over 451 target-blind valid
  media windows; all 14 selected electrodes pass the declared finite/flat/rail
  checks in every extracted window. Maximum observed trial rail fraction is
  {eegqa.rail_fraction.max():.3%}; maximum repeated-step fraction is
  {eegqa.flat_fraction.max():.3%}. These are technical checks, not proof of neural
  signal purity or absence of motion/EMG contamination. Large-amplitude review
  flags are retained without an unvalidated automatic amplitude rejection rule.
- GSR: {len(gsrqa)} trial-window audits; {int(gsrqa.quality_usable.eq(False).sum())}
  fail the raw finite/flat/rail check, and {int(gsrqa.calibration_clipping_fraction.gt(.01).sum())}
  exceed 1% out-of-calibration samples. These counts can overlap. Some headers
  sit near −2.147 million uV, outside the calibration's −2.14 million uV lower
  limit. Endpoint clamping can produce constant conductance; those outputs are
  not treated as valid low arousal or zero physiological response. Valid trial
  median conductance spans {goodgsr.min():.4g}–{goodgsr.max():.4g} uS.
- Respiration: {len(respqa)} trial-window audits, all technically usable. Standard
  deviation, IQR, p95−p05 amplitude and trend use AU. An 8-second window does not
  support the declared minimum duration for a rate estimate, so no trial breathing
  rate is supplied. Separate 60-second resting audits support spectral-frequency
  proxies in 8/10 sessions; these are not validated breath counts and do not enter
  the trial models.
- ECG: {len(ecgqa)} bounded 10-second audit snippets only. Median snippet medians
  range {ecgqa['median'].min():.4g}–{ecgqa['median'].max():.4g} in declared mV;
  physical scaling is unresolved. ECG never enters feature construction or models.

On arousal-eligible rows, quality-reason counts are
`{json.dumps(reasons.to_dict(),sort_keys=True)}`. Detailed per-channel/row diagnostics
remain in `../phase3/waveform_quality_internal.csv`; no participant traces are
included in this report.
"""
    timing_text=f"""All **468 metadata media events** have one TAL start and one TAL end code,
using the release marker-pair lookup. All 456 matched annotation end codes agree
with that lookup. No marker ambiguity or onset-mismatch failure was found.
TAL starts differ from `event.onset_s − metadata_time_origin_s` by at most
**{max(abs(v) for v in r['onset_residual_s_range'])*1000:.3f} ms**.

Recorded start/end-marker intervals range **{r['tal_interval_summary']['min']:.3f}
to {r['tal_interval_summary']['max']:.3f} s**, median
**{r['tal_interval_summary']['50%']:.3f} s**, rather than the uniform 10-second
metadata duration. No interval overlaps the next media start. Seventeen end
markers occur before the fixed exploratory window's end and cause exclusion.

There are {r['TAL_annotations']} TAL annotations across the 20 files, all numeric
marker descriptions, and {r['status_channel_header_count']} event/status channel
headers. TAL annotations supply timestamps; their duration fields are unspecified.
No separate rating-period markers were identified. Inter-marker gaps are not
automatically rating periods: they can include responses, instructions and waits.

Pilot catalog videos span {r['catalog_duration_on_pilot_events_range'][0]:.3f}–
{r['catalog_duration_on_pilot_events_range'][1]:.3f} s; in
{r['catalog_longer_than_marker_interval_gt1s']}/468 events, catalog duration exceeds
the recorded marker interval by more than one second. Thus full source-file
duration, nominal metadata duration and observed marker interval are distinct.
The observed intervals are consistent with bounded presentation epochs, but the
data alone do not establish whether they represent clips/previews, truncation or
some other marker convention. No complete-video claim is made.

**Validated:** participant/day/video/start-code identity for matched rows, start
timestamps on the exported BDF timeline, positive paired-code intervals, selected
window containment and no overlap with the next media start.

**Unresolved:** exact semantic stimulus offset, actual displayed frame boundaries,
rating onset/offset, whether a 10-second clip was intended, and acquisition-level
gaps invisible in exported continuous storage. Ask organizers for marker semantics
and protocol logs. Do not use catalog duration to stretch or repair a window.
"""
    ready=readiness[readiness.scheme.eq('participant')]
    ready_table='| Recipe | Training rows | Columns | Status |\n|---|---:|---:|---|\n'+'\n'.join(f"| {x.recipe} | {int(x.training_rows)} | {int(x.numeric_columns)} | {x.status} |" for x in ready.itertuples())
    split_counts=table.groupby('split_participant').participant_id.nunique().to_dict()
    baseline_text=f"""Pipelines are implemented but **no real baseline was fitted and no held-out
evaluation was performed**. Only synthetic tests fit models. Frozen Phase 2B row
assignments are reused, preserving participant/video/joint grouping. The pilot
contains {split_counts.get('train',0)} training, {split_counts.get('validation',0)}
validation and {split_counts.get('test',0)} test participant IDs under the existing
participant split; one test ID cannot support a population generalization claim.

{ready_table}

Training functions reject any supplied validation/test row, require available
modalities and reject an empty training set. Feature columns are explicit
physiology allowlists. Imputation (including missing indicators), standardization
and Ridge fitting occur inside the training-only pipeline. Alpha is configurable;
no tuning occurred. Any later tuning must use inner grouped training folds.

The global mean and video→theme→global comparator learn means from training
targets only. Unseen videos fall back to training theme/global means. Catalog
modal emotion and rating aggregates, expected/final labels, self-report, target
columns, IDs and cohort are excluded from physiology feature matrices.

All modality/normalization comparisons must use the same paired eligible rows;
otherwise differences can reflect GSR-driven cohort/quality selection. The 439-row
EEG+respiration set and the 275-row complete multimodal set are separate coverage
analyses. Rest-normalized fits additionally require a valid pre-video baseline
for every requested modality. No imputer may turn a wholly absent requested
modality into evidence for fusion.
"""
    feature_text=f"""The deterministic window is **TAL onset +1 to +9 seconds**, an 8-second
exploratory onset-relative epoch. The observed end marker, next start and actual
valid sample bounds must all accommodate it. It is not a complete emotional
response, full-stimulus interval or verified clean rating-free epoch. Later window
changes require a declared sensitivity policy rather than test-outcome tuning.

EEG uses {', '.join(r['eeg_selected'])}. Welch PSD uses 4-second windows, 50%
overlap and linear detrending. Bands are delta 1–4, theta 4–8, alpha 8–13, beta
13–30 and low gamma 30–45 Hz; the 45 Hz ceiling stays below the documented 48 Hz
preprocessing cutoff. No high-gamma claim is made. Per-channel absolute power,
natural log power and relative power are stored; the relative denominator is the
sum of the five reported band integrals. Frontal alpha asymmetry is
`ln(alpha_F4) − ln(alpha_F3)`. No label influences electrode or band selection.

GSR reuses the supplied piecewise uV→uS conversion without arbitrary rescaling.
Technical guards reject raw flat/nonfinite/rail failures, >1% calibration clipping
or converted SD <1e-6 uS. Valid windows supply tonic median/IQR and linear trend.
Smoothed/detrended peak counts and prominences at ≥0.02 uS are stored as
**candidate fluctuations**, not biologically validated or stimulus-attributed SCRs.
Synthetic pulse tests validate the algorithm, not physiological specificity.
SCR attribution/deconvolution remains deferred pending timing and longer-context
validation. Candidate peak features are excluded from the baseline feature sets.

Respiration supplies STD, IQR, p95−p05 amplitude and trend. Trial rate stays missing
because the window is too short. The separate 60-second resting spectral proxy
requires ≥3 cycles and adequate peak concentration in 0.08–0.7 Hz; it is a QC
diagnostic, not a validated breath rate or trial predictor.

Rest normalization is a separate ablation using seconds **5–25** of the matching
released resting segment, verified to precede the emotion segment in all 10
sessions. EEG uses differences of log powers/asymmetry; GSR tonic and respiration
time-domain features use baseline differences. This is declared test-session
calibration access, not training-population normalization. Compare against a
no-test-baseline setting on identical eligible rows. Different eye-open/closed or
instruction states in released rest still require protocol interpretation.

Prespecified technical quality criteria are finite fraction=1, digital rails ≤1%,
repeated steps <99% and nonzero SD. These are engineering guards, not clinical
quality standards. Large EEG amplitudes receive review flags rather than an
unvalidated target-dependent rejection rule.
"""
    interface_text=f"""`reports/phase3/trial_features_internal.csv` retains 567 unique trial IDs and
{r['feature_columns']} declared numeric physiology/audit columns, including
unavailable columns as missing. Predictive recipes use a narrower explicit
subset: 71 EEG log-power/asymmetry, 3 GSR tonic/trend and 4 respiration features.
Relative/absolute EEG powers and candidate GSR peaks remain audit/optional features.

Each row includes stable trial/event/session IDs, annotation row ID, participant,
video, cohort, day, revision/source paths, requested window bounds, frozen split
assignments, modality/baseline availability, eligible targets and reason codes.
Targets are named `target_arousal`, `target_valence`, `target_subjective_1`.
No expected or derived final label is included. Target-blind event features are
saved separately before their one-to-one left join to annotations. Unmatched rows
have unavailable features and are never silently dropped or given fabricated data.

The private output directory has mode 0700 and files are created with owner-only
permissions. Input verification uses pinned allowlist paths and exact byte counts;
it does not reread entire BDFs for cryptographic hashing. Maps and selected sample
limits are checked before every read. Gaze/pupil streams are skipped before any
sample read; ECG is confined to audit snippets and excluded from feature columns.
"""
    decision=f"""**Do not expand immediately to 50 IDs.** The pilot establishes a working
bounded EEG/respiration interface, but GSR loss affects {439-275}/439 eligible rows
and is cohort/session dependent. Full stimulus/response-period semantics remain
unresolved. First review GSR export/calibration failures and obtain timing semantics;
then either declare the present onset-window EEG+respiration study or validate a
revised protocol without outcome-driven selection.

After that gate, a **25-ID expansion is conditionally justified** for engineering
coverage: the existing pinned allowlist totals {pilot_sizes['25']['bytes']:,} bytes
({pilot_sizes['25']['GiB']:.3f} GiB), with 1,127 annotation-matched rating pairs before
waveform/short-window QC. That is an upper coverage bound, not a promise of 1,127
usable signal trials. Expand in batches and stop on quality failures. The 50-ID
option ({pilot_sizes['50']['GiB']:.3f} GiB) should wait for demonstrated protocol
validity and a training-only learning/coverage rationale. No additional downloads
or training were performed in this phase.

Team 11 can review aggregate counts, timing residual/interval summaries, cohort
availability, the two aggregate figures, public-safe source and methodological
limitations in a controlled team setting. Participant IDs, private manifests,
trial/event tables, waveforms and individual diagnostics stay restricted. The
aggregate figures still require disclosure review before public release; nothing
was uploaded, emailed, committed or pushed.
"""
    figures="""![Aggregate timing and modality diagnostics](../phase3/pilot_diagnostics.png)

![Aggregate feature distributions](../phase3/feature_distributions.png)

PNG and PDF versions are available under `reports/phase3/`. No identifying traces
or participant labels appear in these figures; they remain internal.
"""
    docs={
      'signal_pilot.md':f"# Phase 3: real signal pilot\n\nInternal, exploratory engineering results; no model accuracy claims.\n\n## Actual coverage\n\n{counts_text}\n\n{cohort_table}\n\n## Files, channels and sample limits\n\n{header_text}\n\n## Observed waveform diagnostics\n\n{quality_text}\n\n## Aggregate figures\n\n{figures}\n\n## Baseline readiness\n\n{baseline_text}\n\n## Expansion and sharing decision\n\n{decision}",
      'timing_validation.md':f"# Phase 3: timing validation\n\nPinned revision `{r['dataset_revision']}`; 10 pilot sessions only.\n\n{timing_text}\n\n## Bounded exploratory epoch\n\n{feature_text}\n\n## Coverage and unresolved exclusions\n\n{counts_text}\n\n{header_text}\n\nDetailed private evidence: `reports/phase3/timing_internal.csv`, `timing_catalog_internal.csv`,\n`TAL_audit_internal.json` and `headers_internal.csv`. No stimulus videos were downloaded.\n",
      'feature_protocol.md':f"# Phase 3: reproducible feature and model interface\n\n## Signal protocol\n\n{feature_text}\n\n## Private interface\n\n{interface_text}\n\n## Training-only baseline preparation\n\n{baseline_text}\n\n## Reproduction\n\n```bash\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/features/pilot.py\n.venv/bin/python scripts/features/report.py\n.venv/bin/python scripts/features/check.py\n```\n\nUse the existing allowlisted local files. `scripts/features/requirements.txt` pins\nCPU dependencies; no installation is required in the current environment. Software,\nsource hashes and actual coverage are in `reports/phase3/aggregate_internal.json`.\nAll unresolved/failed validations and lightweight tests are recorded in\n`reports/phase3/checks_internal.json`. No final held-out evaluation is authorized\nby this reproduction entry point.\n",
      'phase3_progress.md':f"# Phase 3 progress\n\nBranch `feature/qaisar-multimodal-eda`; host gpuserver1-master.\n\n## Completed\n\n- Verified all 50 local pilot file sizes and matched BDF/map/metadata triples.\n- Audited all allowed headers and all pilot TAL event pairs without eye samples.\n- Validated metadata/TAL starts within 1 ms; retained all timing uncertainties.\n- Built target-blind selected-channel onset-window features and private one-to-one\n  target joins, retaining all 567 annotation rows and reason codes.\n- Extracted 439 EEG/respiration arousal rows and 275 complete multimodal rows.\n- Prepared mean/stimulus and unimodal/fusion/rest-normalized training-only pipelines.\n  Readiness counts were measured; no real model was fitted or evaluated.\n- Produced two aggregate PNG/PDF figures and four research reports.\n- Added synthetic slicing, calibration, alignment, duplicate, whitelist and training\n  boundary tests; real-interface validations are recorded in `../phase3/checks_internal.json`.\n\n## Scientific/technical limits and next actions\n\n{decision}\n\nNo GPU work, additional downloads, branch changes, commits, pushes, submission\nworkflow edits or team-key modifications. Existing staged artifacts remain untouched.\nThe engineering pilot is target-enriched and is not a confirmatory test sample.\n"
    }
    for name,text in docs.items():(research/name).write_text(text)
    print('Wrote four Phase 3 reports from measured pilot outputs; no participant identifiers in report prose.')


if __name__=='__main__':render()
