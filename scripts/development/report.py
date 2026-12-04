"""Measured Phase 3.5 decision reports, with no participant IDs in prose."""
import json
import os
from pathlib import Path
import re

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]


def update_addendum(path,text):
    original=path.read_text() if path.exists() else ''
    original=re.sub(r'^<!-- phase35-owned-start -->.*?<!-- phase35-owned-end -->\s*','',original,count=1,flags=re.S)
    path.write_text('<!-- phase35-owned-start -->\n'+text+'\n<!-- phase35-owned-end -->\n\n'+original)
    path.chmod(0o600)


def render():
    os.umask(0o077);out=ROOT/'reports/phase35';research=ROOT/'reports/research'
    g=json.loads((out/'gsr_summary_internal.json').read_text())
    scope=json.loads((out/'development_scope_internal.json').read_text())
    bias=json.loads((out/'selection_bias_summary_internal.json').read_text())
    e=json.loads((out/'expansion_summary_internal.json').read_text())
    timing=json.loads((out/'paper_timing_comparison_internal.json').read_text())
    metrics=pd.read_csv(out/'development_mae_internal.csv')
    checks=json.loads((out/'checks_internal.json').read_text()) if (out/'checks_internal.json').exists() else {'status':'PENDING'}
    evidence=ROOT/'docs/Dataset_Paper.pdf'
    paper_link='[Dataset_Paper.pdf](../../docs/Dataset_Paper.pdf)'
    guide_link='[DATASET.md](../../DATASET.md)'
    available={r['GSR_group']:r for r in bias['target_distributions']}
    def model_table(panel,target):
        rows=metrics[metrics.panel.eq(panel)&metrics.target.eq(target)]
        return '| Recipe | n / IDs | MAE | Participant-macro MAE | Δ vs mean | Δ vs video/theme |\n|---|---:|---:|---:|---:|---:|\n'+'\n'.join(
            f'| {x.recipe} | {int(x.n)} / {int(x.IDs)} | {x.mae:.3f} | {x.participant_macro_mae:.3f} | {x.delta_mae_vs_global:+.3f} | {x.delta_mae_vs_stimulus:+.3f} |' for x in rows.itertuples())
    def cohort_table():
        return '| Cohort | GSR available / eligible | Raw-flat windows | >1% outside calibration |\n|---|---:|---:|---:|\n'+'\n'.join(
            f"| {x['cohort']} | {x['available']}/{x['windows']} | {x['raw_flat_windows']} | {x['calibration_clipped_windows']} |" for x in g['cohort_coverage'])
    metric_tables='\n\n'.join(f'### {panel} — {target}\n\n'+model_table(panel,target) for panel in scope['panels'] for target in ['arousal','valence'])
    scope_text="""These are fixed-alpha (Ridge α=1), leave-one-participant-ID-out **engineering
diagnostics using only the five frozen training IDs**. Reserved validation/test
participants are neither fitted nor scored. There is no tuning, confidence interval,
R² or accuracy claim. Predictions are not retrospectively clipped to 1–9.

The training scope has 201 annotation rows: 190 eligible rows and 11 original
short-window exclusions. The EEG/respiration panel has 190 rows/five IDs, covering
cohorts 1, 2, 3 and 5. The complete-case panel has 121 rows/four IDs, covering only
cohorts 1, 2 and 5. Cohort 3 contributes no GSR-eligible training rows; cohort 4
has no training ID at all. One of five attempted full-panel folds has no eligible
held-out rows and is explicitly logged, not assigned a fabricated score.

Within each panel and target, all recipes score exactly the same trial IDs and fit
the same other-participant rows. Global/video/theme controls are refitted on that
panel's training folds. Normalized comparisons require corresponding valid
pre-video baselines. Do not compare MAE across the two panels as a modality effect.
Δ is model MAE minus the specified baseline MAE; negative is better. Participant-
macro MAE gives each observed participant equal weight; pooled MAE weights trials.
Four/five development groups are insufficient for publishable comparative inference.
These are participant-ID folds with shared videos allowed, not video-disjoint
or guaranteed person-disjoint evaluations. No reserved experiment is run here.
"""
    audit_text="""The baseline source now exposes a validated arousal/valence target parameter
(`BASELINE_API_VERSION=phase35-v1`) and rejects a requested modality that has no
numeric data even if a stale availability flag says otherwise. Default arousal
behavior remains compatible. No signal window, calibration threshold, band,
electrode choice or Phase 3 feature value changed.

Physiology matrices use explicit 71-EEG, 3-GSR and 4-respiration column allowlists.
No target, final/expected label, participant/trial ID, cohort, source path or catalog
outcome aggregate enters them. Video/theme comparators alone use stimulus metadata,
with means learned exclusively from each fitting fold. A test video's unavailable
mean falls back to the fitting-fold theme mean and then global mean.

Imputation, missing indicators and scaling fit inside each fold's sklearn pipeline.
No adaptive feature selection/tuning occurs. Outcome columns are removed before
calling predict; fit/score participant overlap and reserved-group access are blocked.
Numeric physiology can still encode latent cohort/protocol shifts: excluding
explicit cohort columns does not remove this scientific confound.

The original Phase 3 tables and aggregate were retained byte-for-byte. Its source-
hash snapshot predates this intentional baseline API change; current checks record
the old/new baseline hashes and validate the unchanged extractor/data plus new
training-only boundary tests. Do not silently rewrite the historical snapshot.
"""
    recovery_text=f"""All **164 failures** were re-read as unconverted physical samples and digital
codes from the existing PREPROCESSED recordings, using exactly the original +1..+9 s
epochs and original calibration. The audit also reads the 275 available control
windows and each matching resting 5..25 s window, never target values or eye data.
Unprocessed acquisition/XDF/CURATED signals for these pilot IDs are not available
in this task, so 'raw' here means unconverted PREPROCESSED GSR, not original hardware
measurements.

**Observed mechanisms:** 97 windows fail the unchanged calibration-domain rule;
67 fail raw-flatness checks. All 164 exceed the >1% outside-domain criterion when
inspected directly, including the raw-flat failures whose earlier reason code took
precedence. Of them, {g['failure_windows_near_negative_limit_gt99pct']}/164 spend
>99% of samples within 2 uV of −2,147,483.648 uV. Raw failure medians span
{g['failure_raw_median_uv_range'][0]:,.3f} to {g['failure_raw_median_uv_range'][1]:,.3f} uV.
Some windows contain large transitions (p99 absolute derivative up to
{g['failure_raw_derivative_p99_uv_s_range'][1]:,.1f} uV/s), not a reliable calibrated
physiological response. The diagnostic source-flat threshold is descriptive only
and never changes eligibility.

**Decoder/export evidence:** all 20 GSR record maps declare uV, matching BDF units.
Physical values reconstructed from digital codes and BDF min/max agree with
pyEDFlib to {g['max_decoder_error_uv']:.3g} uV. Every source/prepared min/max pair
agrees in the export provenance ({g['source_ranges_preserved_records']}/20 records).
Three segment records already have an effectively flat source range (≤1e-6 uV)
and three have a source range entirely outside the calibration domain. These
documented source-range problems therefore precede the final BDF quantization step.
The temporal failures in other windows are not thereby localized. This does not establish
whether acquisition, earlier scaling, preprocessing or an upstream sentinel/limit
caused them. Similarity to a numerical limit is a hypothesis, not proof of encoding.

Twenty-three failed windows touch digital endpoints, but none exceeds the 1% rail
threshold. BDF endpoints also reflect the writer's exact-final-range scaling; rail
hits cannot independently establish original sensor saturation. The local decoder
is not shown to be faulty, and constant upstream values contain no recoverable
physiological variation in the released segment.

**Rest/session evidence:** failures occur in five sessions; two have failed rest
GSR as well. Eight of ten resting windows remain usable, so rest does not diagnose
all emotion-segment failures. Availability depends strongly on cohort/session and
protocol in this small two-ID-per-cohort pilot; those effects cannot be separated
causally from participant effects.

**Recovery decision: 0/164 scientifically recoverable with the available evidence.**
No optional correction mode is introduced. The supplied calibration knots, clamps
and rejection thresholds remain unchanged. Do not offset/divide signals, loosen
calibration bounds or interpret clamped conductance as low arousal. Mentor-provided
unit/gain/sentinel documentation or original valid signals are required to justify
a versioned correction. Hardware irrecoverability is not established; local feature
recovery from the present data is unsupported. Candidate GSR peaks remain unverified
fluctuations, not stimulus-evoked SCRs.
"""
    bias_rows='\n'.join(f"| {name} | {x['n']} | {x['IDs']} | {x['arousal_mean']:.3f} ± {x['arousal_sd']:.3f} | {x['valence_mean']:.3f} ± {x['valence_sd']:.3f} | {x['subjective_n']} |" for name,x in available.items())
    bias_text=f"""Descriptive selection audit of all 439 eligible pilot rows (including reserved
groups as explicitly requested; not used for fitting, quality changes or tuning):

| Group | Rows | IDs | Arousal mean ± SD | Valence mean ± SD | Subjective #1 available |
|---|---:|---:|---:|---:|---:|
{bias_rows}

Complete-case mean arousal is {available['complete']['arousal_mean']-available['missing_GSR']['arousal_mean']:+.3f}
points different and mean valence is
{available['complete']['valence_mean']-available['missing_GSR']['valence_mean']:+.3f} points different.
These are descriptive mixtures of repeated trials/cohorts/stimuli, not independent
effects or evidence that failed GSR denotes a low physiological response. Both
groups have complete arousal/valence targets; the selection loss is physiological.
Some IDs appear in both groups. No p-value or causal missingness interpretation is
appropriate here. Within-cohort/protocol means, SDs and medians are saved separately.

{cohort_table()}

Protocol, stimulus category and theme eligibility counts are in private CSVs.
Complete-case fusion clearly evaluates a different mix: cohort 3 loses 63/71 rows,
whereas cohort 4 loses none. The development global-mean arousal MAE changes from
1.470 (190 rows) to 1.112 (121 rows) solely by changing the comparison panel, before
adding any modality. Such a between-panel difference is not a fusion gain.

Next-stage missing-modality strategy: retain an EEG+respiration core on all eligible
rows and test GSR's incremental value only on identical GSR-valid rows. A future
prespecified mask-aware fallback can route to the core when GSR is absent; train
each expert within folds and report the full-population coverage/risk. Audit masks
as cohort proxies and conduct training-only artificial-dropout sensitivity. Never
fill an entirely absent GSR modality and call it measured physiology.
"""
    split_rows='\n'.join(f"| {x['cohort']} | {x.get('train',0)} | {x.get('validation',0)} | {x.get('test',0)} |" for x in e['cohort_split_counts'])
    expansion_text=f"""The existing, unchanged pinned 25-ID manifest contains **125 files /
{e['manifest_total_bytes']:,} bytes ({e['manifest_total_bytes']/2**30:.3f} GiB)**,
including the 10-ID pilot. Its logical addition is 75 files /
{e['logical_additional_bytes']:,} bytes. Current disk inspection finds 95 of 125
files already present with matching sizes (including all needed metadata/maps),
zero size mismatches, and **{e['actual_missing_files']} missing files, all BDFs**.
Actual additional acquisition would be **{e['actual_missing_bytes']:,} bytes
({e['actual_missing_bytes']/2**30:.3f} GiB)**. The exact missing-file allowlist is
`reports/phase35/additional_allowlist_internal.json`; it is a plan, not an approval
or an executed download. Paths/sizes were checked against the existing pinned
remote inventory without new remote requests.

Storage check ({e['checked_at']}): shared-filesystem free space is
{e['shared_filesystem_free_bytes']:,} bytes ({e['shared_filesystem_free_bytes']/2**30:.1f} GiB),
and the data workspace is writable. This is not a personal quota or a reservation.
The quota tool is unavailable and user quota is **unverified**; confirm it before
acquisition and allow additional space for reproducible features/checkpoints.

Frozen participant assignments would become **13 train / 8 validation / 4 test IDs**:

| Cohort | Training IDs | Validation IDs | Test IDs |
|---|---:|---:|---:|
{split_rows}

This adds multiple reserved test IDs, but only across cohorts 1, 4 and 5; cohorts
2/3 still have no test ID in this selection. Cohort 4 gains **only one training ID**,
insufficient for a defensible within-cohort cross-participant conclusion. The
fixed 25-ID set improves engineering coverage, not guaranteed statistical validity
or person-disjointness. No subject is replaced or chosen from model performance;
the original hash splits and dataset revision are preserved.

**Decision: conditional go for 25-ID development expansion, not for confirmatory
evaluation; no-go for automatic 50-ID acquisition.** Before downloading: confirm
quota and acquisition approval; agree on the paper-aligned timing interpretation;
freeze the EEG/respiration core and conservative GSR missingness policy; require
the same per-record/window QC and report cohort selection. Do not require an
unsupported GSR correction to proceed with a declared EEG/respiration study.
Obtain mentor guidance on additional cohort-4 training coverage under a separately
predeclared design, preserving all existing reserved IDs. No download occurred.
"""
    paper_text=f"""Read the complete **19-page** {paper_link}, including the supplementary material,
all figures/tables, and the full official {guide_link}. References below use physical
PDF page numbers, since the manuscript has no consistent printed pagination.

| Verified source fact | Evidence | Consequence for this project |
|---|---|---|
| Preparation is 5 seconds | p.4 Figure 1C | Do not include preparation without a verified phase boundary |
| Video presentation is nominally 10 seconds | p.4 Figure 1C; p.5 stimulus design | Uniform 10 s metadata is protocol-consistent, not inherently a timing error |
| Valence/arousal and optional dominance follow video, until response | pp.4,6; Figure 1C | Ratings are targets; do not assume intervening gaps are clean response-free signal |
| Ranked emotion selection follows ratings | pp.4,6,16 | Up to three selections are subjective outcomes, not predictors |
| Cohort 1 whole-number ratings; cohorts 2–5 continuous scales | pp.2–3 Table 2 | Preserve observed numeric ratings; do not round/harmonize away cohort differences |
| Fully randomized presentation in cohorts 1–2; randomized emotion blocks in 3–5 | pp.2–3 Table 2 | Order/stimulus/cohort dependencies remain relevant |
| Dominance only in cohorts 3–5 | p.3 Table 2 | Secondary dominance analyses have different eligibility |
| 0.5–48 Hz zero-phase EEG FIR, T9/T10 removal, average reference, Picard ICA | pp.4–5 | Current low-gamma ceiling 45 Hz is conservative; no preprocessing rerun |
| ICLabel rejection: eye probability ≥0.75; muscle/line/channel-noise ≥0.90 | p.5 | Preprocessing is documented, not independently reproduced from this pilot |
| Peripheral 50 Hz notch, Q=30 | p.4 | Available PREPROCESSED GSR is not original acquisition data |
| Derived final labels combine default, expected, ranked self-report and rating-based KDE | pp.7,11–14 | Final labels are dependent on outcomes and are not independent subjective truth |
| A person can hold multiple participant IDs across cohorts | p.2 | ID-disjoint evaluation is not guaranteed person-disjoint |

Additional preprocessing detail: the paper specifies ICA whitening/centering,
extended non-orthogonal Picard, up to 500 iterations, tolerance 1e-7 and seed 5489.
This is source documentation, not proof of each release file's exact filtering or
component removals. Gaze/pupillometry remain excluded regardless of paper statements
about their acquisition/upsampling. The pilot stores events as TAL annotations,
not the separate event/status channel described in the manuscript.

Supplement pp.11–14: emotion-specific Gaussian KDEs use first-ranked responses and
valence/arousal with bandwidth scaling 0.2; scores are normalized with epsilon
1e-12 and a cumulative 78% membership set feeds rule-based label refinement. The
decision tree can choose expected, ranked subjective or default labels. Scores are
not released. Repetition and Mahalanobis rules contribute to flags. Do not recreate
KDE/label-derived features on validation/test outcomes. The p.11 one-sided repetition
description and p.18 Table 4's absolute-z rule differ and require clarification.

Supplement pp.15–19 describes rating/class distributions and video-level ellipses;
its 30,669 and 54,579 observation counts refer to source-paper analyses, not our
filtered training release. Do not substitute those counts for release observations.
The paper documents a nominal design; the source catalog can contain longer assets.

## Pilot timing reconciliation

All 468 numeric start/end media pairs were already audited in Phase 3; no EEG
features are regenerated here. Starts agree with metadata within 1 ms. TAL intervals
are 7.221–10.472 s (median 10.254), while catalog durations vary. Comparing each
interval with `min(10 s, source_catalog_duration)` gives median residual
{timing['marker_minus_min_10_catalog_s']['50%']:.3f} s and range
{timing['marker_minus_min_10_catalog_s']['min']:.3f} to
{timing['marker_minus_min_10_catalog_s']['max']:.3f} s. Thirty-one media events refer
to source assets shorter than 10 s; 17 intervals end before +9 s. A capped nominal
presentation plus software timing is a plausible explanation, **not a verified
physical frame or response-period boundary**. The previous blanket implication
that 10-second metadata contradicts the protocol is superseded by this paper evidence.

Keep **+1..+9 s as the unchanged primary exploratory feature window**, with all
original bounds/end-marker exclusions. A separate prospective **+1..+6 s** timing
sensitivity is defined but **not extracted/scored** in Phase 3.5; do not select a
winning window from reserved outcomes. Comparing windows later must distinguish
changed temporal features from changed inclusion of short videos. No preparation,
rating or emotion-selection signals are added without verified boundaries.
"""
    conclusion="""**Keep H1 as the primary falsifiable question, not a demonstrated effect:**
can compact physiology add to a training-only stimulus/expectation comparator for
personal arousal? Current fixed-alpha models do not demonstrate this. EEG-only and
fusion generally underperform simple controls in these engineering folds. The
small complete-panel respiration difference (1.086 vs mean 1.112) is not evidence
of a reproducible gain. Physiology-only versus comparator MAE also does not by
itself test incremental value; a prospective comparator-plus-physiology or properly
cross-fitted stimulus-residual experiment is still needed.

**H4 remains backup/ablation, not a justified pivot:** resting normalization is
inconsistent across targets/panels. It improves complete-panel valence fusion
(4.044→2.403) but remains worse than the stimulus comparator (1.333); it worsens
complete-panel arousal fusion (1.688→1.912). Do not choose a headline from one
favorable tiny-subset result. Better population coverage and training-only model
complexity control are required before comparing scientific hypotheses.

Publishable cross-participant claims remain blocked by five/four development IDs,
target-enriched selection, no training cohort 4, a one-ID original test slice,
cross-cohort identity uncertainty, GSR missingness, unverified exact phase boundaries
and an untuned 71-feature EEG model under domain shift. Finite feature values and
passing engineering checks do not establish neural specificity or emotional decoding.
"""
    questions="""1. What does GSR near −2,147,483.36 uV denote in the acquisition/export chain:
   an invalid-code/ADC limit, scaling convention or real sensor output? Can you
   provide original unit/gain/offset and device/sentinel documentation?
2. Can original or CURATED data verify the affected sessions without a broad
   download, and why do source/prepared ranges already contain flat/out-of-domain
   values? Is a validated calibration-mode revision available?
3. Are media start/end codes sent at actual frame presentation or at software
   transitions? What explains ~0.25 s median extra marker time and shorter clips?
   Are preparation/rating/emotion-selection phase markers or frame logs available?
4. Are reported rating-scale/cohort conventions exactly those of the released
   training CSVs, and is person linkage available through privacy-preserving IDs?
5. Was the hackathon release prefiltered? How should all-zero available outlier
   flags be reconciled with the manuscript screening criteria and differing totals?
6. Can we predeclare adequate cohort-4 training coverage while preserving existing
   reserved IDs and frozen evaluation rules? The 25-ID manifest gives only one.
"""
    docs={
      'paper_alignment.md':'# Phase 3.5: original-paper alignment\n\n'+paper_text,
      'gsr_diagnostics.md':'# Phase 3.5: GSR failure and recovery investigation\n\n'+recovery_text+'\n\n'+cohort_table()+'\n\n![Aggregate GSR diagnostics](../phase35/gsr_diagnostics.png)\n\n## Selection consequence\n\n'+bias_text,
      'development_baselines.md':'# Phase 3.5: training-only development baselines\n\n'+scope_text+'\n\n'+metric_tables+'\n\n## Leakage and implementation audit\n\n'+audit_text+'\n\nPer-participant and per-cohort results are in `reports/phase35/development_per_participant_internal.csv` and `development_per_cohort_internal.csv`; private predictions/fold manifests retain exact scored IDs. Unbounded Ridge predictions sometimes leave 1–9; counts/ranges are recorded, not silently clipped.\n\n![Development-only MAEs](../phase35/development_mae.png)\n\n'+conclusion,
      'expansion_plan.md':'# Phase 3.5: fixed 25-ID acquisition decision\n\n'+expansion_text+'\n\n## Missing-modality policy\n\n'+bias_text,
      'phase35_decision.md':'# Phase 3.5: Team 11 research-engineering decision\n\n**No calibration recovery is justified; no physiology gain is established. Conditional 25-ID engineering expansion is reasonable, with explicit cohort and quota limits.**\n\n## Trustworthy scope\n\nThe original 439 bounded EEG/respiration rows and 275 GSR-valid rows remain unchanged. EEG/respiration pass technical window checks; physiological specificity, actual SCRs and short-window breath rates remain unvalidated. ECG and all gaze/pupil signals stay excluded from models.\n\n## GSR finding\n\n'+recovery_text+'\n\n## Development evidence\n\n'+scope_text+'\n\n### Arousal: identical 190-row panel\n\n'+model_table('eeg_resp_matched','arousal')+'\n\n### Arousal: identical 121-row panel\n\n'+model_table('complete_fusion_matched','arousal')+'\n\nFull secondary-valence tables, participant-macro metrics and private per-ID results are in [development_baselines.md](development_baselines.md).\n\n'+conclusion+'\n\n## Paper and interpretation update\n\nThe complete 19-page paper confirms preparation 5 s → nominal video 10 s → ratings → ranked emotions (Figure 1C, physical p.4). The unchanged +1..+9 s epoch is protocol-consistent but remains exploratory, not frame-verified full-response coverage. The nominal 10 s itself is not a scientific contradiction. Exact phase boundaries and the 7.221–10.472 s marker intervals still need interpretation; no preparation/rating signals were added. See [paper_alignment.md](paper_alignment.md).\n\n## Missingness and fair comparison\n\n'+bias_text+'\n\n## Expansion decision\n\n'+expansion_text+'\n\n## Mentor questions\n\n'+questions+f"\n\n## Verification and sharing\n\nCurrent checks: **{checks['status']}**. Source/data/provenance, fold boundaries and tests are in `reports/phase35/checks_internal.json`. No reserved validation/test participant was fitted or scored; no GPU, BDF download, merge, commit or push occurred. The existing index is unchanged. Private outputs are owner-only. Team sharing may use reviewed aggregate tables/figures and methods; do not publish per-ID predictions, signal diagnostics, target tables, manifests or credentials.\n",
    }
    for name,text in docs.items():
        path=research/name;path.write_text(text);path.chmod(0o600)
    addendum="""## Phase 3.5 current protocol update — 15 November 2026

This addendum supersedes the prior missing-paper/timing interpretation and updates
the execution status; the earlier Phase 2B protocol below is retained as history.
The complete 19-page paper confirms 5 s preparation and nominally 10 s video before
ratings/ranked emotion selection. Keep +1..+9 s primary; +1..+6 s is a separately
predeclared, unexecuted sensitivity. Do not include other phases without timing logs.

Conservative GSR calibration and all eligibility thresholds remain unchanged;
0/164 failures are defensibly recovered. EEG/respiration is the core, with GSR
comparisons only on matched complete-case rows. Baseline API phase35-v1 adds an
explicit arousal/valence target and per-modality numeric-data checks. Fixed α=1
LOPO diagnostics ran only on the original training IDs: 190 rows/five IDs or
121 rows/four IDs. No reserved validation/test fit or score, tuning, confidence
interval or final-performance claim. See `development_baselines.md` for all MAEs
and `phase35_decision.md` for negative/mixed results and limitations.

Conditional 25-ID expansion is planning only: 30 currently missing BDFs,
3,951,588,954 bytes; personal quota unverified; only one cohort-4 training ID.
H1 remains the primary question, H4 a backup ablation; neither is validated here.
"""
    update_addendum(research/'experimental_protocol.md',addendum)
    progress=f"""## Phase 3.5 progress — 15 November 2026

- Read all 19 paper/supplement pages and figures plus the official guide; recorded
  protocol/preprocessing/label dependencies with physical-page evidence.
- Re-audited all 164 GSR failures and 275 controls plus 10 rest windows, target-blind;
  no scientifically supported local correction or eligibility change.
- Reviewed baseline leakage boundaries and versioned the backward-compatible
  target API; ran fixed-alpha training-ID-only LOPO diagnostics on matched panels.
- Quantified missingness/cohort/protocol/stimulus and target-distribution selection
  descriptively; reserved rows were not used for model fitting/scoring.
- Prepared the exact missing 25-ID allowlist and storage/split review, with no
  acquisition. Wrote the five decision reports. Current checks: {checks['status']}.
- Preserved the Phase 3 feature table/aggregate and existing Git index. No GPU,
  submission changes, commits, merges, rebases or pushes.

Next: mentor clarification of GSR source units/limits and marker phase semantics;
quota/acquisition approval; conditional 25-ID development with frozen IDs/masks;
predeclare additional cohort-4 coverage and training-only model complexity control.
The previous progress entry below describes earlier phases only.
"""
    update_addendum(research/'progress.md',progress)
    for path in out.iterdir():
        if path.is_file():path.chmod(0o600)
    print('Wrote five Phase 3.5 decision reports; preserved prior protocol/progress below versioned addenda.')


if __name__=='__main__':render()
