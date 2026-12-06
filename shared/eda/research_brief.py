"""Render internal meeting reports from the measured population aggregate."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def render(out=ROOT / 'reports/eda', research=ROOT / 'reports/research'):
    r=json.loads((out/'population_aggregate_internal.json').read_text())
    c,m,s,p=r['counts'],r['metadata'],r['splits'],r['pilot_options']
    d=r['disagreements']
    expected=d['expected_emotion_label__self_reported_emotion_1']
    default=d['default_emotion_label__self_reported_emotion_1']
    final=d['final_emotion_label__self_reported_emotion_1']
    ci=expected['bootstrap_95_percentile_interval']
    research.mkdir(parents=True,exist_ok=True)
    cohort_rows='\n'.join(f"| {x['cohort']} | {x['raw_rows']:,} | {x['sentinel_rows']:,} | {x['final_n']:,} | {x['subjective_n']:,} | {x['ratings_n']:,} | {x['dominance_n']:,} |" for x in r['cohort_coverage'])
    cohort_table='| Cohort | Raw rows | Sentinel rows | Final | Subjective #1 | V+A pair | Dominance |\n|---|---:|---:|---:|---:|---:|---:|\n'+cohort_rows
    split_rows='\n'.join(f"| {name} | {sum(v['raw_rows'] for k,v in a['partitions'].items() if k!='excluded'):,} | {a['partitions']['excluded']['raw_rows']:,} | {a['partitions']['train']['subjective_n']:,} / {a['partitions']['validation']['subjective_n']:,} / {a['partitions']['test']['subjective_n']:,} | {a['full_metadata_event_support']['test']['subjective_n']:,} |" for name,a in s.items())
    split_table='| Scheme | Retained raw | Excluded raw | Subjective train / validation / test | Test subjective + full metadata event |\n|---|---:|---:|---|---:|\n'+split_rows
    pilot_rows='\n'.join(f"| {size} | {x['files']} | {x['bytes']:,} | {x['GiB']:.3f} | {x['verified_matched_trials']:,} | {x['subjective_trials']:,} | {x['valence_arousal_trials']:,} |" for size,x in p.items())
    pilot_table='| Participant IDs / sessions | Files | Exact bytes | GiB | Full-event-matched trials | Subjective #1 | V+A pairs |\n|---|---:|---:|---:|---:|---:|---:|\n'+pilot_rows
    findings=[
        f"**Coverage is target-dependent:** {c['raw_trials']:,} raw trials from {c['trial_participant_ids']} IDs include {c['sentinel_trials']:,} sentinel rows. {c['final_target_n']:,} final labels come from {c['labeled_participant_ids']} IDs; subjective targets are {c['subjective_target_n']:,} rows from {c['subjective_participant_ids']} IDs.",
        f"**Ratings cover more people:** {c['rating_pair_n']:,} paired valence/arousal ratings from {c['rating_participant_ids']} IDs, all within 1–9. Dominance has only {c['dominance_n']:,} values. The participant table has {c['participant_table_rows']} IDs, including {c['sentinel_participant_rows']} sentinel rows; neither total is the usable supervised sample size.",
        "**Cohort changes the target:** cohort 1 has 0/8,353 subjective labels, while cohort 2 has 11,032/11,034. Dominance is absent in cohorts 1–2. Cross-cohort subjective classification cannot include cohort 1 as a labeled evaluation domain.",
        f"**Personal expectation often differs from experience:** {expected['disagree_n']:,}/{expected['paired_n']:,} expected/subjective pairs disagree ({expected['disagree_fraction']:.2%}); participant-ID cluster-bootstrap 95% interval {ci[0]:.2%}–{ci[1]:.2%} (1,000 replicates, seed 11). Default/subjective disagreement is {default['disagree_n']:,}/{default['paired_n']:,} ({default['disagree_fraction']:.2%}).",
        f"**Final labels are not direct reports:** {final['disagree_n']:,}/{final['paired_n']:,} final/subjective pairs differ ({final['disagree_fraction']:.2%}). Final labels depend on other annotation sources; their agreement is not independent human reliability.",
        f"**Same-video variability is substantial descriptively:** all {c['videos']} observed videos have multiple subjective categories. Median within-video SD is {c['median_within_video_valence_sd_ge5']:.3f} valence and {c['median_within_video_arousal_sd_ge5']:.3f} arousal (252 videos with ≥5 rating pairs). After grouping by video and cohort, {r['ratings']['rating_arousal']['by_video_cohort']['within_ss_fraction']:.2%} of row-weighted arousal sums of squares remains within cells. This does not establish physiology predictability.",
        f"**Stimulus identity is a serious confound:** between-video means account for {r['ratings']['rating_valence']['by_video']['between_ss_fraction']:.2%} of valence and {r['ratings']['rating_arousal']['by_video']['between_ss_fraction']:.2%} of arousal sums of squares. In-sample video-modal subjective share is {c['in_sample_video_modal_subjective_fraction']:.2%}, versus {c['global_modal_subjective_fraction']:.2%} for the global modal class. These are descriptive, optimistically fitted associations, not held-out accuracy.",
        f"**Metadata is broad but not universal:** {m['files']} PREPROCESSED JSON files ({m['local_bytes']:,} bytes) describe {m['participant_ids']} IDs and {m['unique_sessions']} sessions: 596 emotion-video, 590 rest and 223 artefact segments. Six sessions lack rest and 373 lack artefact; task absence varies by protocol.",
        f"**Supervised signal coverage is smaller:** {m['annotation_join_reasons']['matched_full']:,}/{c['final_target_n']:,} final-label rows have unique marker/video matches fully inside the declared segment. This includes {m['subjective_annotation_joins']['matched_full']:,} subjective rows from {m['fully_matched_subjective_participant_ids']} IDs and {m['rating_pair_annotation_joins']['matched_full']:,} rating pairs from {m['fully_matched_rating_participant_ids']} IDs. There are 69 partial media events, 48 of which join annotations; filename mismatches and ambiguous joins are zero.",
        f"**Integrity and sensitivity gates matter:** {c['incomplete_trial_keys']} rows lack a complete day-based trial key, with 0 duplicate complete keys. All 29,514 video joins succeed against 256 catalog entries, of which 4 have no trial rows. All {c['final_target_n']:,} available flags are zero, so flagged-vs-unflagged sensitivity is unidentifiable in this release. Repeated participant/video exposure occurs in {c['repeated_participant_video_pairs']} pairs."
    ]
    finding_text='\n\n'.join(f'{i}. {x}' for i,x in enumerate(findings,1))
    rank_table="""| Rank | Proposal | Question clarity | Observed coverage | Evaluation validity | Effort feasibility | Interpretability | Total /25 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | H1: personal response beyond stimulus expectations | 5 | 4 | 4 | 4 | 5 | 22 |
| 2 | H4: resting normalization across people/cohorts | 4 | 4 | 4 | 4 | 4 | 20 |
| 3 | H3: quality-aware selective prediction | 4 | 3 | 3 | 3 | 4 | 17 |
| 4 | H2: latency-aware EEG/GSR fusion | 4 | 2 | 2 | 2 | 3 | 13 |

Scores are explicit engineering judgments on a 1–5 scale (higher is better),
equally weighted. They are not statistical estimates. Coverage and timing gates
below motivate them. Novelty is unverified; no literature review was performed."""
    target_text="""**Primary endpoint:** numeric `rating_arousal` on the observed 1–9 scale;
`rating_valence` is a prespecified secondary regression target. Retain raw scores,
exclude missing/sentinel targets, and report eligibility denominators. Require a
unique participant/day/start-marker/video match and full declared event coverage
before any signal-target pairing. Do not infer an absent day or use metadata
ratings as replacements. Numeric scope is ordinal scale treated as regression;
check an ordinal sensitivity model if time permits.

**Secondary endpoint:** `self_reported_emotion_1`, the observed 12-category direct
response. Cohorts 2–5 only have this target; missing responses are not neutral.
Do not replace them with `final_emotion_label`. Ranked second/third labels are
optional multilabel sensitivity analyses with separately reported coverage.
Dominance and derived final-label classification are exploratory only.

Targets, final/default/expected labels, rating-tool metadata and flags are not
physiology features. Expected labels may encode earlier individualized responses;
use them only in a separately declared expectation comparator after provenance
and availability-at-prediction-time are resolved."""
    baseline_text="""- Training-only global mean / majority-class reference, then stimulus/category
  references. For shared-video evaluation use train-only video means/modes. For
  unseen videos use a prespecified global or train-only theme/default mapping;
  never estimate a held-out video's mean from its test labels.
- EEG-only, GSR/respiration-only and regularized late fusion using compact CPU
  features after the signal pilot. Prespecify window boundaries; quality statistics
  accompany each prediction. Compare full fusion with modality removal and with
  equal feature/model capacity where practical.
- Compare physiology added to the same expectation comparator against that
  comparator alone. Evaluate arousal/valence MAE and secondary macro-F1; report
  participant-averaged metrics as well as trial-weighted metrics. Within-video
  response contrasts and training-estimated stimulus residuals address H1 directly.
- Fit all scaling, imputation, feature selection and hyperparameters within grouped
  training folds; validation chooses settings, and the frozen test is evaluated
  once. Use participant-cluster bootstrap intervals for participant-held-out tests,
  video-cluster intervals for video tests and a prespecified two-way group bootstrap
  for joint tests. Compare paired per-group errors with uncertainty; do not use
  independent-trial t-tests. Report all exclusions and missing-modality coverage.
- Prespecify flags sensitivity, but report that the observed flag field has no
  positive cases. Rare guilt labels (208 total; only nine in the annotation-only
  joint test) require caution and per-class intervals. Never merge classes after
  looking at test performance. No baseline models were trained in this audit."""
    split_text=f"""{split_table}

Assignments use stable SHA256 group hashes, seed 11, 60/20/20 thresholds in
expectation. All raw rows determine group assignments; no targets influence the
partition. Actual proportions differ. All 263 incomplete keys are explicitly
excluded. Missing targets and sentinel rows may retain an assignment but never
become training examples for that target. Target counts above are post-split audits.

All prohibited intersections are zero. Participant-only splits share all 252 videos
between train and test; video-only splits share 342 participant IDs. They answer
different questions. Person-disjointness is not guaranteed without identity linkage.

The participant–video graph has {r['participant_video_connected_components']} connected component, so a
component-only joint partition cannot create three nonempty independent sets.
Independent participant/video hashes with crossing-cell exclusion retain 12,700
rows ({12700/c['raw_trials']:.2%}); 16,551 crossing edges plus 263 incomplete keys are excluded.
The joint split has all 12 subjective classes, but only 7 guilt validation rows
and 9 guilt test rows before metadata filtering. It is usable as a conservative
secondary annotation design, not yet evidence of a well-powered signal benchmark.
Full metadata-event target support is reported separately; BDF quality can reduce
it further. Audit classes after extraction without tuning the split on outcomes.

These annotations have been inspected for this research briefing. Treat the
current splits as internal development benchmarks, not an untouched confirmatory
test. Freeze any final benchmark policy now and avoid further outcome-driven changes."""
    pilot_text=f"""{pilot_table}

**Recommend the 10-ID option next**, after team approval of acquisition and the
10-second event interpretation. It contains two IDs per cohort, one session per
ID, matched PREPROCESSED rest/emotion BDFs and their record maps/metadata. Paths and
sizes were checked against the pinned remote file listing; no BDF was downloaded.
Options are nested and deliberately prioritize subjective/disagreement coverage;
this is an engineering sample, not random population sampling. Cohort 1 contributes
ratings but no categorical subjective labels. Do not use this target-enriched pilot
as a confirmatory performance benchmark. GiB is bytes/2^30, excluding feature-output
space and filesystem overhead. The total includes metadata files already local.

Private IDs and exact allowlists are in `../eda/pilot_10_internal.json`,
`pilot_25_internal.json` and `pilot_50_internal.json`. No private IDs appear in
this briefing. Dry-run from the repository root:

```bash
.venv/bin/python shared/eda/download_pilot.py reports/eda/pilot_10_internal.json
```

The script downloads only allowlisted pinned files if deliberately invoked with
`--download`. It was run in dry-run mode only. Use EEG, GSR and respiration channels;
exclude gaze/pupils and defer ECG scaling. The multimodal BDF container still carries
other channels: download size is for the full container, not an eye-data analysis.
Read selected channels/windows, respect record-map/metadata/channel sample limits
and storage padding, and preserve clipping/missing/ambiguous reason codes.
Initial feature engineering and regularized baselines are CPU work. No GPU
allocation is needed for this audit; GPU training remains a later explicit decision."""
    timing_text=f"""All {m['video_events']:,} metadata media events last exactly 10 seconds;
catalog durations range 7.27–490.33 seconds. These are different recorded definitions,
not proof that catalog duration is the correct extraction window. All event onsets
were aligned using `onset_s - metadata_time_origin_s`. {m['timing_status']['full']:,}
events are fully contained and 69 are partial; maximum uncovered partial duration is
{m['max_partial_uncovered_s']:.3f} s. No media events are wholly outside their segment.
All 1,409 segment event-index lists are empty despite these events: use recomputed
timing, not the lists. Maximum declared alignment residual is
{m['max_alignment_residual_s']:.6f} s. Sample counts/durations are positive, but no BDF
header, actual stored samples, record-map channel content or waveform was validated.

There are {m['no_event_match_existing_session']:,} unmatched annotation rows with an
existing metadata session and {m['no_event_match_missing_session']:,} with no matching
session, in addition to 263 missing-day keys. The 10,014 media events with no annotation
match must not receive labels by positional assignment. One metadata session's ID
is absent from the participant table, so its cohort remains unknown. No inferred
identity repair was applied. Marker pairs all exist in the release lookup, but
event metadata does not independently verify actual end-marker arrival in a signal.

Metadata `emotion_label` is a separate source and is never substituted for final
or subjective targets. Its `rating_tool` values are `emotinder`/`default`, describing
selection provenance; they do not validate how each final training rating was
collected. Cohort/protocol is a descriptive proxy, not an independently observed
rating instrument. Ask for the actual collection-method mapping before attributing
cohort rating differences to the interface or instrument."""
    summary=f"""# Phase 2B: full annotation and PREPROCESSED metadata EDA

Generated: {r['generated_at']}. Revision: `{r['dataset_revision']}`.
Internal research output; aggregate figures still require disclosure review.

## Ten verified findings

{finding_text}

## Cohort denominators

{cohort_table}

Demographic age/gender availability is 353/383 IDs each; observed ages are 19–69.
There are 37 participant-table IDs without trial rows. Known-day annotations span
609 sessions including held-out rows; metadata covers a different 596-session
universe. Never subtract these session totals as if they represented matched sets.

## Evaluation support

{split_text}

## Reproduction

```bash
.venv/bin/python shared/eda/remote_inventory.py
.venv/bin/python shared/eda/population.py
.venv/bin/python shared/eda/research_brief.py
```

Remote inventory reads file metadata only. The full EDA reads four CSVs and all
596 local JSONs, reuses `run.table_audit`, and performs no signal reads or training.
`population_aggregate_internal.json` contains exact aggregate results, software,
seed, source hashes and limitations; `input_provenance_internal.json` records
local hashes and all 600 download-cache revision stamps (all match the pinned
revision). Reproducible numeric results exclude audit timestamps.

See `data_quality.md`, `../research/team_brief.md` and `figures/` for details.
The prior sample report remains archived in `phase1_sample_summary.md`.
"""
    (out/'summary.md').write_text(summary)
    quality=f"""# Phase 2B: integrity, metadata and leakage audit

Generated: {r['generated_at']}. Local/internal, pinned revision `{r['dataset_revision']}`.

## Annotation integrity

All 29,514 rows were retained for raw coverage; 2,266 contain `TESTSUBJECT`.
The participant table has 383 IDs and 29 sentinel rows. Sentinel values are missing,
not neutral, numeric zero or usable targets. No trial participant ID is absent
from demographics. No observed ID crosses cohort codes, but multiple IDs could
still represent the same person; person linkage is unavailable.

The candidate `(participant_id, day, start_marker)` and expanded
`(participant_id, day, start_marker, end_marker, video)` keys each have 263 incomplete
rows and zero duplicate complete rows. Missing-day rows are 261 in cohort 1 and
2 in cohort 2. Do not impute day or deduplicate by video alone. Thirty-seven
participant/video pairs repeat; that is 37 excess trial rows, not necessarily errors.
All video/marker lookup joins succeed; 4/256 catalog videos have no annotation rows.
Themes match on every available pair. There are 84 observed themes and 252 videos.

All available valence/arousal/dominance values are in 1–9. Twenty-seven rows with
final labels lack a V+A pair. The 27,248 available `flagged_outliers` values are
all 0; the other 2,266 are sentinel/missing. No flag-positive sensitivity estimate
is possible, and flag 0 does not establish good signal quality. All observed
emotion values belong to the documented 12-category vocabulary.

## Metadata audit and timing limits

{timing_text}

Durations and protocol/task coverage by cohort are in `segment_coverage_by_cohort.csv`
and `protocols_by_cohort.csv`. Private anomaly rows are in
`metadata_anomalies_internal.csv`; annotation reason codes are in
`annotation_event_joins_internal.csv`. The 30,252 media events refer to PREPROCESSED
only; CURATED was not counted as additional observations.

## Leakage safeguards

{split_text}

Derived final labels combine expected/default/self-report/rating information.
Do not feed these sources to a physiology predictor of one another. Personalized
expected labels and catalog modal/mean response columns can encode target
information. Never use `videos.csv` fields `modal_emotion`, `modal_emotion_share`,
`mean_valence` or `mean_arousal` as predictive covariates; they are dataset-level
outcome aggregates. Estimate any stimulus baseline from training folds only.

Presentation-order summaries/correlations are descriptive and cohort-confounded;
missing order is not random and conventions may differ. Do not treat cross-cohort
order indices as a harmonized time variable. Same-video and same-cohort variation
does not distinguish real personal differences from measurement noise or selection.

## Disclosure and Git

All participant/session tables, split assignments, detailed figures, pilot IDs,
manifests and reports stay local under ignored `reports/` or `data/`. The seven
aggregate plots have no participant IDs but are internal until reviewed for public
sharing. They are not automatically public because they are aggregated.

The pre-existing index includes restricted/unreviewed report artifacts and local
tool configuration files. It was left untouched. Ignore rules do not remove those staged files.
No commit/push/merge/rebase, submission change, team-key change or GPU job occurred.
"""
    (out/'data_quality.md').write_text(quality)
    feasibility=f"""# Phase 2B: research direction decision

Generated: {r['generated_at']}. Descriptive annotation/metadata evidence only.

{rank_table}

## 1 — H1: physiology beyond stimulus expectations — primary

Question: does adding EEG/GSR/respiration reduce subjective-response prediction
error beyond a training-only stimulus/expectation comparator? Primary arousal,
secondary valence, then first-ranked subjective emotion. Coverage: 27,221 rating
pairs/317 IDs and 18,876 subjective labels/211 IDs; full metadata-event joins reduce
these to 20,190/304 and 14,572/203. Expected/subjective disagreement is 54.66%;
within video+cohort arousal SS remains 63.52%. This motivates a test, not support
for physiological prediction or a causal personalized effect.

Use participant and video held-out tests plus the reduced joint sensitivity set.
Baselines are global, train-only stimulus/theme/expectation and unimodal signals;
ablate modality fusion, expectation inputs and disagreement strata. Use paired
group-error bootstrap intervals and within-video contrasts. Main threats: stimulus
recognition, selection, rating-method/cohort shifts, uncertain window duration and
multiple IDs/person. Effort is moderate, beginning with the 2.490 GiB pilot. A
negative result would bound how much compact physiology adds beyond stimulus
priors, rather than imply no emotional physiology exists.

## 2 — H4: resting normalization — fallback

Question: does declared pre-video rest calibration improve arousal/valence
generalization across IDs and cohorts? Metadata has 590 resting segments and
{m['full_event_and_rest_rating_n']:,} full-event-matched rating rows in sessions
also declaring rest ({m['full_event_and_rest_subjective_n']:,} subjective rows).
Actual signal quality remains unverified. Use EEG/GSR/respiration, identical
train-only ridge/late-fusion models and raw-vs-rest-normalized features; compare
with a no-test-baseline setting. Hold IDs and cohorts out, with video-held-out
sensitivity. Compare paired group MAE and bootstrap intervals, keeping calibration
access explicit. Threats: baseline timing/availability, altered emotion information,
cohort instruments and tiny cohort-5 categorical support. Effort is moderate and
uses the same pilot. A negative result would show that resting normalization is
not a sufficient correction for this observed domain shift under the tested policy.

## 3 — H3: quality-aware selective prediction

Question: do measured quality and modality disagreement improve risk–coverage and
calibration of the same subjective targets? The annotation target ceiling is H1's,
but none of the 27,248 available flags is positive and no waveform quality labels
have been verified. Artefact segments occur in only 223/596 sessions. Do not use
flags as a quality ground truth. Use EEG/GSR/respiration plus declared quality
features; compare no rejection, fixed train-selected thresholds, confidence-only
gating and quality-plus-confidence gating with a common base predictor. Evaluate
risk–coverage area, calibrated intervals and equal-coverage group MAE; bootstrap
groups and preserve excluded-trial coverage. Threats: selective cohort/target
exclusion and quality features that encode stimulus intensity. Extra validation
effort and optional artefact data beyond the current pilot make this a second
iteration. A negative result distinguishes unhelpful gating from weak base models.

## 4 — H2: latency-aware EEG/GSR fusion

Question: can train-selected temporal alignment improve subjective arousal over
static fusion? Nominal targets match H1, but valid poststimulus windows and GSR
latency coverage are not established: all media durations are 10 s and 69 are
partial. Start with EEG/GSR (respiration as an ablation), and compare fixed windows,
static fusion and nested-training-only lag/window selection. Freeze windows before
test evaluation; use paired group errors and multiple-comparison control for lag
search. Threats: onset-definition ambiguity, adjacent-trial/response contamination,
autocorrelation and window selection overfit. Effort is highest; the same containers
may suffice but longer verified contexts are needed. A negative result would limit
the value of latency adaptation at the verified timing resolution. Defer until
organizers explain event durations and actual onset semantics.

## Proposed targets, evaluation and data footprint

{target_text}

{split_text}

{pilot_text}
"""
    (research/'feasibility.md').write_text(feasibility)
    protocol=f"""# Phase 2B: experimental protocol

Generated: {r['generated_at']}. Annotation EDA complete; signal extraction/modeling
has not started. Novelty and physiological predictive value remain unverified.

## Targets and eligibility

{target_text}

## Frozen development splits

{split_text}

## Baselines, ablations and uncertainty

{baseline_text}

## Timing gate and acquisition

{timing_text}

{pilot_text}

Confirm organizer timing and ECG questions before extracting pilot features.
Use `relative_onset = onset_s - metadata_time_origin_s`. Read only necessary
EEG/GSR/respiration channels and trial windows. Bound valid reads by record-map,
metadata and channel sample counts, distinguishing BDF storage padding. Require
unambiguous joins; log `incomplete_annotation_key`, `no_event_match`,
`ambiguous_event`, `video_mismatch`, `partial`, `missing_signal` and
`insufficient_valid_samples` explicitly, and retain all original denominators.
Never silently reconstruct missing markers, day values or labels.

Freeze the pipeline configuration, seed, input/source hashes, dataset revision,
package versions, split manifests and training-only fit state. Do not train on
competition-held-out sentinel rows or fill their missing labels. Treat the current
label-inspected split as development evidence; reserve final evaluation with a
predeclared policy and no adaptive split search. No physiology accuracy claim is
permitted until signals, targets and uncertainty checks have been validated.
"""
    (research/'experimental_protocol.md').write_text(protocol)
    image_names=r['figures'][:5]
    images='\n\n'.join(f"![{name[3:-4].replace('_',' ')}](../eda/figures/{name})" for name in image_names)
    brief=f"""# Team 11 meeting briefing — 15 November 2026

**Decision proposed:** primary H1, predicting personal arousal beyond stimulus
expectations; fallback H4, resting-normalized cross-ID/cohort arousal prediction.
The annotations show personal-response variation and strong stimulus confounding.
They do not demonstrate physiological prediction. Start with the balanced 10-ID
engineering pilot after resolving the timing definition; no GPU model is needed yet.

This internal briefing uses all four CSVs and all 596 PREPROCESSED metadata JSONs
at `{r['dataset_revision']}`. No BDF signals were opened. No data or outputs were
published. All numerical denominators below are observed, not dataset-paper counts.

## Ten verified findings

{finding_text}

## Five meeting figures

These aggregate plots remain internal pending disclosure review. PNG and PDF
versions exist; two additional plots show metadata timing and split coverage.

{images}

## Population, targets and evaluation

{cohort_table}

{target_text}

{split_text}

## Research ranking

{rank_table}

Full questions, coverage, modalities, baselines, ablations, uncertainty plans,
threats and negative-result interpretations are in [feasibility.md](feasibility.md).

{baseline_text}

## Data acquisition and compute

{pilot_text}

## Workload for four teammates

| Owner role | Concrete responsibility | Review boundary |
|---|---|---|
| Teammate 1 — Qaisar/research engineering | Annotation/metadata provenance, event joins, split manifests and reproducibility | Validate all label joins and preserve reason-coded coverage |
| Teammate 2 — EEG | Allowed-channel EEG pilot reads, compact spectral features and rest normalization | Independent checks of origins, samples and train-only transformations |
| Teammate 3 — autonomic/quality | GSR calibration, respiration features, quality measures; ECG clarification | No eyes/pupils; do not use flag 0 as quality truth |
| Teammate 4 — evaluation/integration | CPU baselines, grouped metrics/intervals, error analysis and team presentation | No test-driven tuning; preserve submission interface and team configuration |

Names beyond Qaisar should be assigned in today's meeting. Pair-review the
EEG/autonomic temporal alignment and the evaluation boundary before model fitting.

## Milestones to 30 November 2026

| Date | Deliverable and decision gate |
|---|---|
| 15 Nov | Agree on H1 primary/H4 fallback, target definitions, development split policy and organizer questions |
| 16–17 Nov | Approve/download only the 10-ID allowlist; verify record maps, onset semantics, sample bounds and trial coverage |
| 18–20 Nov | CPU EEG/GSR/respiration features and QC; freeze windows after timing validation; no broad BDF scans |
| 21–23 Nov | Train-only stimulus references, unimodal regularized models and fusion; nested grouped tuning |
| 24–26 Nov | H4 ablation, cohort/video/joint-held-out sensitivity, group-aware intervals and coverage audit |
| 27–28 Nov | Freeze model and experimental claims; perform final held-out evaluation under the agreed policy |
| 29 Nov | Reproduce from pinned inputs, review disclosure and integration via team PR process |
| 30 Nov | Team-approved submission, final briefing and reproducibility package |

Expansion to 25/50 IDs is conditional on pilot integrity and budget approval.
If timing cannot be resolved, freeze signal claims and deliver the annotation,
confounding and evaluation-validity result rather than fabricate a signal finding.

## Questions for today's meeting

1. Do 10-second events describe previews, full exposure or a fixed analysis epoch,
   and where are verified full-stimulus onsets/offsets and response periods?
2. Why do 6,747 final-labeled rows lack a participant/day/marker event match,
   and can organizers supply the missing correspondence without heuristic repair?
3. Can person IDs be linked across cohorts? What is the actual rating-instrument
   mapping, and are personalized expected labels available at prediction time?
4. Is arousal regression the agreed primary endpoint, with cohort-1 exclusion
   limited to the subjective categorical endpoint?
5. Who owns the four workstreams, and is the 2.490 GiB 10-ID pilot the acquisition
   budget? Do not equate this target-enriched pilot with a confirmatory test set.
6. What are the ECG gain/offset units, and is any eventual GPU experiment needed
   after compact CPU baselines? ECG remains excluded until clarified.

Key limits: no waveform validation yet; no person linkage; cohort-instrument
confounding; derived labels are dependent; all-zero flags; small rare-class support.
Detailed integrity results: [../eda/data_quality.md](../eda/data_quality.md).
"""
    (research/'team_brief.md').write_text(brief)
    progress=f"""# Team 11 progress — Phase 2B

Generated: {r['generated_at']}. Branch: `feature/qaisar-multimodal-eda`.

## Completed

- Verified the research environment, repository and feature branch; reviewed the existing
  staged artifacts without modifying the index. No commit, push, merge or rebase.
- Verified four CSVs and all 596 local PREPROCESSED JSONs. All 600 input cache stamps
  match the pinned revision; recorded local hashes, source hashes and package versions.
- Ran reusable full-population analysis extending Phase 1 `table_audit`; produced
  cohort/participant/session, label/rating, stimulus and missingness tables.
- Audited all metadata sessions/segments/events, canonical timing and annotation
  joins; retained reason codes and internal session-specific anomalies.
- Generated deterministic participant/video/joint splits, verified real-table
  prohibited overlaps are zero, and audited target/class/metadata-event support.
- Created seven PNG/PDF figures and this meeting briefing with exact denominators,
  hypothesis ranking, target definitions, baselines, responsibilities and milestones.
- Prepared exact pinned remote allowlists for 10/25/50 IDs and a default-dry-run
  file-level downloader. No recording or stimulus-video payload was downloaded.
- Added synthetic timing, split, variance, uncertainty and allowlist tests; run
  results and syntax/diff/provenance checks are recorded in `../eda/phase2b_checks.json`.

## Next steps

1. Resolve the 10-second timing definition, unmatched annotations, cross-cohort
   identity linkage, collection-method mapping and ECG scale with the team/organizers.
2. Approve the recommended 10-ID engineering pilot; verify actual sample counts,
   channel maps and windows before any physiology-target analysis.
3. Freeze primary arousal and secondary targets and evaluation policy; implement
   CPU features and training-only baselines after the pilot validity gate.
4. Review the pre-existing staged restricted reports before any future commit.
   Current reports/data/manifests remain local; no automatic publication is safe.

No GPU work, signal feature extraction, model training, submission modification or
team-key change occurred. Current findings establish descriptive feasibility only.
"""
    (research/'progress.md').write_text(progress)
    print('Wrote team brief, feasibility, protocol, progress, EDA summary and data-quality reports.')


if __name__=='__main__':
    render()
