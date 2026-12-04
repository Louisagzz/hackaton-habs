"""Render measured Phase 4A aggregate reports. Per-ID results stay private."""
import json
from pathlib import Path

import pandas as pd
from phase4a_run import ROOT,OUT


def table(frame,columns):
    lines=['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']
    for values in frame[columns].itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{x:.4f}' if isinstance(x,float) else str(x) for x in values)+' |')
    return '\n'.join(lines)


def render():
    metrics=pd.read_csv(OUT/'metrics.csv');scope=json.loads((OUT/'scope_internal.json').read_text())
    expansion=json.loads((OUT/'expansion_summary_internal.json').read_text());coverage=json.loads((OUT/'coverage_summary.json').read_text())
    conditioning=pd.read_csv(OUT/'conditioning_internal.csv')
    out=ROOT/'reports/research'
    primary=metrics[metrics.experiment.eq('primary_alpha100')]
    cols=['recipe','n','IDs','mae','macro_mae','delta_stimulus','macro_delta_stimulus','delta_mean','macro_delta_mean','folds_better_stimulus']
    common='''These are **training-only engineering diagnostics**, not generalizable performance estimates or scientific validation. Only the existing five frozen training participant IDs enter fitting, inner tuning and scoring. Reserved validation/test participants and competition-held-out labels are not evaluated. The target here is personal arousal (1–9); no secondary valence experiment was added. The original +1..+9 s primary epoch, GSR calibration, rejection thresholds and feature table are unchanged.

The frozen training scope has 201 annotation rows, with 11 original window exclusions. The matched EEG/respiration panel has **190 rows / 5 IDs** (cohorts 1, 2, 3, 5); the complete-GSR panel has **121 rows / 4 IDs** (cohorts 1, 2, 5). GSR loss is **69/190** training rows. One complete-panel held-out fold has zero eligible rows and is logged without a score. All primary and rest-normalized comparisons use the same rows, including valid pre-video rest baselines. Exact ID lists, folds and row hashes are private in [scope_internal.json](../phase4a/scope_internal.json); per-ID errors are in [per_participant_internal.csv](../phase4a/per_participant_internal.csv).

Each outer fold holds out one training participant ID. All compared models fit exactly the other participants' matched rows. Trial-weighted MAE weights trials; participant-macro MAE weights each observed participant equally. Δ = model error minus reference error; negative favors the model. Repeated trials do not increase the independent participant count. Five/four IDs are insufficient for publishable significance, confidence intervals, or model selection; ID-disjoint is not guaranteed person-disjoint across cohorts.
'''
    methods='''Primary α=100 was fixed before executing Phase 4A. Numeric features use a fitting-fold median imputer (empty columns retained), then fitting-fold standardization. Stimulus models jointly fit one-hot video and theme terms with physiological covariates in a single ridge regression. Category vocabularies are learned within each fitting fold; unseen videos/themes contribute zero dummy coefficients, leaving the intercept and any seen category. Categories are not standardized. This is a proper additive model, with no target-derived stimulus encoding or residual shortcut.

The stimulus-only reference uses exactly the same design and penalty as its augmented counterpart. At α=100 it is strongly shrunk toward the mean; the legacy training video→theme→global lookup is retained separately. Improvement over this regularized comparator must also improve over the global mean to be practically interesting. The mean and all stimulus terms are refitted within every fold. Only video/theme identity and explicitly allowlisted physiology enter model matrices. No trial/participant ID, cohort/protocol, subjective reports, expected/final labels or target-derived metadata enter the primary design.

The prespecified secondary α grid is 0.1, 1, 10, 100, 1000. A nested diagnostic selects α independently for each recipe by inner participant-macro MAE (ties favor stronger regularization), using only the outer fitting participants: 4 inner groups on the core panel and 3 on the complete panel, leaving 3/2 fitting IDs per inner fold. No outer participant outcome selects α. Inner choices are privately recorded, and α sensitivity is not used to promote a feature family. No prediction is clipped or calibrated to the target scale.
'''
    incremental='# Phase 4A: direct incremental physiology comparison\n\n'+common+'\n## Model contract\n\n'+methods
    for panel in ('eeg_resp_matched','complete_fusion_matched'):
        incremental+='\n## Primary '+panel+'\n\n'+table(primary[primary.panel.eq(panel)],cols)+'\n'
    incremental+='''
C/E/F/H use the 8-feature compact EEG family; D/G use 4 respiration features. I adds the 3 original GSR features only on GSR-valid rows. J rows are the prespecified rest-normalized secondary versions of C–I. “original71” applies the new plain imputer/scaler/ridge pipeline to all 71 original EEG covariates; “legacy71_alpha1” and “legacy71_resp_alpha1” call the unchanged historical baseline implementation, including its missing indicators. “legacy_video_theme” is the original lookup comparator, not the primary additive stimulus model.

## Nested α diagnostic

'''
    for panel in ('eeg_resp_matched','complete_fusion_matched'):
        incremental+='### '+panel+'\n\n'+table(metrics[metrics.experiment.eq('nested_alpha')&metrics.panel.eq(panel)],cols)+'\n\n'
    incremental+='''## Interpretation

On 190 rows, stimulus MAE is 1.4565 and stimulus+EEG+respiration is 1.5269 (Δ **+0.0704**, improvement in only 2/5 folds); the global mean is 1.4698. Stimulus+EEG also worsens MAE (1.5244). Stronger regularization fixes much of the original engineering instability without demonstrating incremental EEG information.

Stimulus+respiration gives 1.4426 (Δ **−0.0139**, 3/5 folds better) and nested tuning gives 1.4137 versus its nested stimulus reference 1.4654 (Δ −0.0517, 4/5 folds better). These are candidate engineering signals requiring a larger, frozen, training-only development sample; neither improves every fold, and no final model is selected from them.

On 121 complete rows, stimulus is 1.1070, stimulus+EEG+respiration 1.0864 (Δ −0.0205, 3/4 folds better), and stimulus+EEG+respiration+GSR 1.0800 (Δ −0.0270, 2/4 folds better). GSR's additional difference over H is only −0.0065 on the same rows. The EEG+respiration contrast reverses under nested α: 1.0939 versus stimulus 1.0687 (Δ +0.0252, 1/4 folds better). No consistent EEG/fusion H1 gain is established.

Rest normalization does not rescue the primary conclusion. Full normalized fusion is 1.1216 versus the same 1.1070 complete-case stimulus baseline. Inspect all J rows rather than selecting a favorable result. Between-panel errors are not modality contributions. No reserved validation/test outcome was used to select a window, family, penalty, prediction clipping or calibration.

Reproducibility: [metrics.csv](../phase4a/metrics.csv), private predictions, exact paired row hashes, dependency versions and source hashes are in `reports/phase4a/`. See [phase4a_decision.md](phase4a_decision.md) for execution commands and checks.
'''
    (out/'incremental_value.md').write_text(incremental)
    audit_table=conditioning.groupby('family').agg(features=('features','first'),minimum_rank=('rank','min'),maximum_nonzero_condition=('nonzero_singular_condition','max'),maximum_heldout_abs_z=('heldout_max_abs_z','max'),maximum_correlated_pairs=('pairs_abs_correlation_gt095','max')).reset_index()
    complexity='''# Phase 4A: complexity and stability audit

'''+common+'''
## Prespecified covariates

| Family | EEG features | Definition |
|---|---:|---|
| Original | 71 | 14 electrodes × 5 log-bandpowers + F4−F3 alpha asymmetry; historical baseline preserved |
| Regional | 10 | Frontal and posterior mean log-bandpower in each original band |
| Differences | 5 | Frontal minus posterior mean log-bandpower per band |
| Asymmetry | 1 | Original F4−F3 alpha logpower |
| Aggregates | 5 | All-selected-electrode mean log-bandpower per band |
| Compact (primary) | 8 | 5 global aggregates + frontal−posterior alpha/beta + frontal alpha asymmetry |
| Compact core fusion | 12 | Compact EEG + original 4 respiration amplitude/trend features |
| Compact full fusion | 15 | Core + original 3 GSR tonic/spread/trend features |

Bands remain 1–4, 4–8, 8–13, 13–30, 30–45 Hz. Frontal: Fp1/Fp2/F3/F4/F7/F8/Fz. Posterior: P3/P4/Pz/O1/O2. Global uses the original 14 electrodes. Means of logpowers equal log geometric-mean power, not log arithmetic-mean power. Each summary requires at least half the selected region's electrodes rounded up; unavailable summaries are imputed within folds. No supervised feature selection, new spectral bands, raw-signal filtering, or window search is performed. Normalized inputs use the original target-blind trial-minus-pre-video-rest features.

## Training-only distribution and conditioning

'''+table(audit_table,list(audit_table.columns))+'''

These singular conditions use standardized fitting-fold EEG matrices, excluding numerically zero singular values; rank deficiency is explicitly recorded, not hidden by the finite condition. The 71-feature design has rank 70: the asymmetry is a deterministic difference of two included alpha covariates. High correlation and 71 covariates versus only 4 outer fitting participant groups make apparent row counts misleading. Ridge remains invertible; this diagnoses susceptibility, not a solver failure. Compact EEG has full rank 8 and maximum nonzero condition 16.12 versus 200.78 for the original design. The maximum held-out standardized value drops from 7.20 to 4.20.

Original training EEG absolute bandpower spans 0.105–4254.018 µV², and its largest feature-specific 99th percentile is 2080.517 µV². Original log-feature extrema are −2.254 to 8.356. These are finite but heterogeneous; no extreme is silently removed, winsorized, or called a validated neural response. The original audit's source feature values remain unchanged. Mean absolute participant feature offsets relative to pooled SD average 0.658 for original EEG and 0.685 for compact EEG; aggregation improves conditioning without removing participant shifts.

Training cohort/protocol support is 59 rows/1 ID in cohort 1 (PerfumFemme2025), 51/1 in cohort 2 (protocolimage), 35/1 in cohort 3 (protocolaudio), and 45/2 in cohort 5 (protocolNRJ). Cohort 4 is absent. Cohort, protocol and participant effects are too confounded to isolate causally. Private fold standardization, subject offsets, feature quantiles, power distributions and cohort summaries are recorded separately. These inspect only the frozen training partition.

## Stability versus predictive information

The unchanged α=1 original EEG baseline has MAE 2.3132, with 3/190 predictions outside 1–9; adding respiration gives 2.3139 with 4 outside. On the complete panel, original EEG+respiration reaches −2.104 to 10.431. Compact EEG at α=100 has MAE 1.5370 and zero outside-scale predictions (range 4.736–6.326); α=100 original EEG also improves to 1.5510 with none outside. Both shrinkage and dimension reduction matter. Improved stability does not show useful physiology: compact EEG still loses to mean 1.4698 and stimulus 1.4565 on the core panel.

## Prespecified α sensitivity (no selected winner)

'''
    for panel in ('eeg_resp_matched','complete_fusion_matched'):
        sensitivity=metrics[metrics.experiment.str.startswith('sensitivity')&metrics.panel.eq(panel)]
        pivot=sensitivity.pivot(index='experiment',columns='recipe',values='mae').reset_index()
        complexity+='### '+panel+'\n\n'+table(pivot,list(pivot.columns))+'\n\n'
    complexity+='''Original EEG at α=0.1 has 41/190 outside-scale predictions and MAE 3.083; compact EEG has none across the grid. At α=1000 most models approach the mean, which explains improved MAE without establishing a neural effect. Fixed α=100 is the pre-execution primary engineering choice; nested tuning is secondary and remains limited by tiny independent-group counts. Original instability and weak incremental signal are distinct findings. More complex models are not justified by this audit.
'''
    (out/'model_complexity.md').write_text(complexity)
    fallback=metrics[metrics.experiment.eq('fallback')]
    missing='''# Phase 4A: missing-modality strategy

'''+common+'''
## Fold-trained fallback implemented

`GSRFallback` in `scripts/development/phase4a_models.py` trains an EEG+respiration core on all fitting-fold eligible rows. It trains a separate EEG+respiration+GSR expert on that fold's valid-GSR rows only, requiring at least two fitting IDs. At prediction, valid GSR routes to the full expert when available; missing GSR routes to the core. No unavailable GSR reading is manufactured. Each expert learns its own preprocessing and optional stimulus terms within that fold. Availability is used for routing, never added to the primary regression design. Invalid GSR calibration, thresholds and values remain unchanged.

Across development, complete-case coverage is 121/190 = 63.7%; fallback coverage is 190/190 = 100% of the eligible training core panel, not of all 201 annotations. The 11 invalid windows remain excluded. Existing Phase 3 population eligibility (439 core, 275 complete, 164 GSR failures) is cited without repeating its reserved-outcome audit. No new reserved labels were inspected.

## Availability is a cohort proxy

'''+table(pd.read_csv(OUT/'coverage_by_cohort_protocol.csv'),['cohort','protocol','available_gsr','rows','IDs'])+'''

No training cohort-3 row has usable GSR; all cohort-1 rows do. Cohort 2 is mixed; cohort 5 loses only one row. The indicator strongly tracks cohort/protocol, and two cohorts have only one training ID each. Missing GSR is not a direct arousal measurement or a missing-at-random assumption.

## Same 190-row fallback evaluation

'''+table(fallback,cols)+'''

The routed expert trains on a selected row subset; its gain relative to the core mixes training-distribution selection, routing and added measurements. The `routed_without_gsr_values` control uses exactly the same routing and expert training subsets but excludes all GSR numeric values. It achieves MAE 1.3886 versus 1.3845 for the full fallback, a difference of only −0.0041. A fold-trained availability-specific mean alone gives 1.4182. These negative controls explain why the larger routed gain cannot be attributed to GSR physiology.

The direct matched 121-row H→I comparison isolates the additional GSR covariates under the same training rows: 1.0864→1.0800 (−0.0065), with an inconsistent fold pattern. Fallback scores use 190 rows and broader core training; never compare them with the 121-row complete-case scores as a modality gain. Private per-ID results and every paired prediction remain available for audit.

Unit tests verify that unavailable GSR values can be arbitrarily changed without changing fallback predictions; experts train only on valid fitting rows; and the core is used when no GSR expert can be constructed. This is a working engineering architecture, not a validated final model.
'''
    (out/'missing_modality_strategy.md').write_text(missing)
    scale=f'''# Phase 4A: acquisition and coverage plan

**Conditional engineering expansion only. No download was authorized or executed. Personal quota remains a blocker.**

Pinned dataset: `{json.loads((OUT/'remote_metadata_internal.json').read_text())['revision']}`. Both the local declaration/inventory and a fresh Hugging Face metadata-only request agree. Every 25-ID manifest path and exact size matches that pinned remote listing. No dataset payload was fetched by that request. Exact path/size/status evidence is private in `reports/phase4a/expansion_files_internal.csv` and `remote_metadata_internal.json`.

The unchanged manifest has 25 IDs, 125 files, **6,627,176,618 bytes**. Logical expansion over the 10-ID manifest is 75 files / 3,953,090,320 bytes. Present files: {expansion['present_size_ok_files']} with matching sizes; mismatches: {expansion['size_mismatch_files']}. Actual acquisition remains **30 BDFs / 3,951,588,954 bytes**. The executable private allowlist is `reports/phase4a/additional_allowlist_internal.json`; `download_authorized` is false.

Storage checked at {expansion['checked_at']}: **{expansion['shared_filesystem_free_bytes']:,} free bytes** on the shared filesystem; workspace writable. The quota command is unavailable, and no applicable per-user allowance was verified. Free space does not establish quota. Confirm remaining quota with the filesystem administrator and reserve at least the acquisition bytes plus an explicit allowance for feature tables, outputs and any Hub temporary/cache copies before authorizing acquisition.

Frozen assignments remain **13 train / 8 validation / 4 test IDs**:

'''+table(pd.DataFrame(expansion['cohort_split_counts']),['cohort','train','validation','test'])+f'''

The selection was target-enriched (subjective/disagreement/rating coverage), one selected session per ID; it remains an engineering sample, not a representative benchmark. Cohort 4 has one training ID. Test support in this selection remains limited to cohorts 1/4/5; cohorts 2/3 have no test ID. No reserved ID is reassigned, fitted, scored or selected by model performance.

## Exact commands, prepared and dry-run only

```bash
# Recompute and validate metadata/storage plan; this downloads no files.
.venv/bin/python scripts/development/phase4a_scaleup.py
# Validate the exact additional 30-file allowlist. Executed: dry run only.
.venv/bin/python scripts/eda/download_pilot.py reports/phase4a/additional_allowlist_internal.json
# ONLY after explicit acquisition approval and quota verification:
.venv/bin/python scripts/eda/download_pilot.py reports/phase4a/additional_allowlist_internal.json --data data --download
```

The downloader pins the revision, validates unique safe PREPROCESSED paths and exact byte totals, and checks each resulting size. Recompute the plan immediately before approved acquisition; do not silently reuse stale missing-file counts. This task did not run the third command. The original fixed-10-ID feature extractor must be parameterized for the reviewed expanded manifest before re-extraction; do not simply run it expecting 25-ID coverage. Retain +1..+9 s timing/QC and save features to a new versioned directory.

## Additional label-blind training coverage proposal

Before further feature extraction, freeze a separate proposal targeting at least five existing frozen-training IDs per cohort. Keep all 25 original IDs; use only existing metadata and frozen split identities, require resting-state and emotion-video records, use the first eligible metadata day, and rank remaining IDs by SHA256(`phase4a-coverage-v1:` + ID). Do not read outcome counts, label values or model results for this ranking. Five per cohort is an engineering coverage floor, not a power calculation or proof of representativeness.

The concrete private proposal selects **{coverage['additional_IDs']} additional training IDs**: cohort 1 +2, cohort 2 +2, cohort 3 +1, cohort 4 +4, cohort 5 +3. It would yield 25 training IDs, five per cohort, while preserving all existing validation/test assignments. Exact IDs/days and hashes are private in `coverage_candidates_internal.csv`. Additional absent payload would be **{coverage['additional_absent_files']} files / {coverage['additional_absent_bytes']:,} bytes**, separately allowlisted in `coverage_allowlist_internal.json` and **not approved or acquired**. It is not bundled into the 30-file decision. Sample-selection bias and cross-cohort person linkage remain unresolved.

Recommended acquisition decision: retain the conditional 25-ID engineering plan; first confirm quota and review the additional cohort-4 training proposal. Do not automatically acquire 50 IDs or evaluate reserved groups. Freeze an expanded development design before any new outcomes are used.
'''
    (out/'scaleup_plan.md').write_text(scale)
    integration='''# Phase 4A: proposed HABS execution integration

The official [README](../../README.md), [DATASET](../../DATASET.md), [requirements](../../requirements.txt) and [process.py](../../process.py) were inspected. The required entrypoint is:

```python
def process(data_dir: Path, out_dir: Path) -> None:
    ...
```

The proposed isolated implementation is [phase4a_adapter.py](../../scripts/development/phase4a_adapter.py). Shared `process.py`, workflow, keys and root dependencies are unchanged. The adapter does not submit a GPU job or alter the submission workflow.

## Implemented and tested now

- The exact two-argument function writes only to a distinct output directory and rejects input-path escapes and output directories inside the read-only input root.
- With `data_dir/phase4a/trial_features_internal.csv`, it verifies the reviewed feature-table SHA256 and pinned revision, filters to the exact five frozen training IDs, and fits only valid available arousal targets. It writes an inspection model artifact with feature names, medians/scaler parameters, category vocabularies, ridge coefficients and configuration. It produces no reserved or competition-held-out predictions. The global mean, stimulus model, core and optional GSR expert are retained.
- Without that prepared bundle, the named P001 PREPROCESSED resting-state sample is a target-blind interface smoke test. Only the original selected EEG/GSR/respiration channels and 5..25 s rest interval are read, one bounded channel buffer at a time; ECG and eye samples are not read. It reports QC and feature counts. The local sample contains no emotion-video recording or labels, so no arousal model or scientific score is claimed.
- Exact configuration is frozen in the adapter/models: pinned revision, reviewed table SHA, 8 EEG + 4 respiration + optional 3 GSR features, α=100, original +1..+9 s trial window and 5..25 s rest normalization. No randomness, outcome-dependent selection or calibration is introduced.
- Synthetic tests cover unknown stimulus categories, target-free prediction, fold-only scaling, reserved split rejection, nested group separation, invalid input/hash handling and fallback routing. Real sample outputs are deterministic across repeated calls; the real prepared-feature fit is exercised without evaluation.

Run the isolated interface now:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/development/phase4a_adapter.py --data sample --out reports/phase4a/interface_sample
```

The prepared-bundle route was also called through the two-argument interface using a temporary local copy of the reviewed feature table, with artifacts under `reports/phase4a/interface_prepared_contract`. Exact dependency versions and source hashes accompany development results. Proposed additions are in `scripts/development/phase4a_requirements.txt`; root requirements stay intact.

## Integration steps still required before submission

1. Team review must choose the scientific output and freeze a model/configuration with adequate training coverage. Phase 4A does not choose a final model from tiny-subset scores. The current JSON artifact is an inspectable development fit; a model reload/inference API and competition prediction file/schema are not yet specified by the official contract and remain to be integrated.
2. Parameterize the existing bounded extractor to accept a reviewed session/file manifest and `data_dir`; remove its fixed repository-data/10-ID paths. Reuse `audit_header`, marker alignment, `sample_window`, `extract_window` and unchanged calibration/quality checks. Resolve only named records. Read selected channels and trial slices; do not load a recording-wide DataFrame or walk every BDF. Do not rerun extraction merely for this adapter sanity check.
3. On a raw `/data` mount, use the packaged private approved manifest/config rather than expecting to create `/data/phase4a`. Write the derived feature bundle under `out_dir`, then pass it to the fit/predict stage using its approved provenance digest. An expanded feature hash/training allowlist must be reviewed and versioned; the current adapter deliberately rejects a different bundle. The current implementation does not claim raw `/data` end-to-end extraction/training is complete.
4. Parse `TESTSUBJECT` as missing. Select numeric targets in 1–9 and exclude sentinel/invalid target rows before fitting. Preserve frozen local development/validation/test boundaries. Competition-held-out targets must never be synthesized, inferred from expected/final labels, or used for fitting; missing targets identify inference-only rows when that route is explicitly chosen. Trial keys join labels to features but never become covariates.
5. Have the team explicitly wire a thin import into shared `process.py` and add the approved dependencies only when ready. Run the official `habs run --data ./sample --out ./out` after that change. It currently invokes the team's existing resting-alpha example; invoking it now would not validate the proposed adapter. No `habs run`/submission claim is made here.

## Resources and runner scope

The official README provides a read-only `/data` mount and describes GPU jobs as minutes to an hour; it does **not** specify exact CPU/RAM/time limits. Confirm those limits with HABS before scale-up; do not invent a resource allowance. The proposed ridge training is CPU-only, with BLAS threads limited to one in reproducible commands. The sample smoke check uses one BDF handle and bounded 20-second channel windows; the trial extractor uses eight-second windows. Memory/time measurements for the sample are in `reports/phase4a/interface_timing.txt` and are not a guarantee for the full runner workload. Future extraction should process one session at a time, checkpoint per-session feature tables in `out_dir`, enforce explicit session/trial budgets, and resume from provenance-verified artifacts.

A GPU runner is optional for these models. Reading `/data` later would need no network downloads; no write, cache, token, key or temporary artifact should target that mount. No GPU job was started in Phase 4A.
'''
    (out/'submission_integration_plan.md').write_text(integration)
    decision='''# Phase 4A: Team 11 decision

**Compact EEG improves numerical stability; incremental EEG information is not established. Preserve the EEG+respiration core, investigate the modest respiration result on a larger frozen training design, and keep GSR optional.**

'''+common+'''
## Decision evidence

| Matched panel | Model | Trial MAE | Participant-macro MAE | Δ vs same-fold stimulus | Better stimulus folds |
|---|---|---:|---:|---:|---:|
| 190 / 5 IDs | Mean | 1.4698 | 1.5894 | +0.0133 | 0/5 |
| 190 / 5 IDs | Stimulus | 1.4565 | 1.5764 | 0 | — |
| 190 / 5 IDs | Stimulus + EEG | 1.5244 | 1.6254 | +0.0679 | 1/5 |
| 190 / 5 IDs | Stimulus + respiration | 1.4426 | 1.5562 | −0.0139 | 3/5 |
| 190 / 5 IDs | Stimulus + EEG + respiration | 1.5269 | 1.6208 | +0.0704 | 2/5 |
| 121 / 4 IDs | Mean | 1.1122 | 1.3224 | +0.0053 | 0/4 |
| 121 / 4 IDs | Stimulus | 1.1070 | 1.3171 | 0 | — |
| 121 / 4 IDs | Stimulus + EEG + respiration | 1.0864 | 1.2820 | −0.0205 | 3/4 |
| 121 / 4 IDs | Stimulus + EEG + respiration + GSR | 1.0800 | 1.2622 | −0.0270 | 2/4 |

Primary models use the prespecified fixed α=100 additive formulation. The unchanged lookup stimulus baseline is 1.6158/1.2694 on the two panels, illustrating comparator sensitivity. Nested tuning is strictly within outer fitting participants: EEG+respiration loses to nested stimulus on both panels (Δ +0.0969 / +0.0252). Respiration improves the nested comparison (Δ −0.0517 / −0.0192), but never in every fold. Gains are not robust enough for a scientific claim or final model choice.

The 8-feature EEG design has full rank and much better conditioning than the original 71-feature design (maximum nonzero condition 16.12 vs 200.78). Core compact EEG α=100 has no outside-scale predictions versus 3/190 for the preserved EEG α=1 baseline; core EEG+respiration has none versus 4/190 originally. Strong regularization also stabilizes the 71-feature design. Stability improvement and useful physiological information are separate questions.

GSR fallback is implemented and tested, covering all 190 eligible core trials. Its MAE is 1.3845, but the same routing/subset training without GSR measurements gives 1.3886 and an availability-only mean gives 1.4182. Routing encodes cohort/protocol selection. Do not interpret its apparent gain as GSR signal. Calibration and all 164 previously invalid windows remain unchanged; no recovery was attempted.

## Acquisition and integration decisions

The pinned 25-ID engineering expansion still requires 30 BDFs / 3,951,588,954 bytes, with no size mismatches. Fresh remote metadata verifies the revision and file sizes. Shared storage is available; personal quota is unverified and acquisition remains unapproved. Exact dry-run/conditional download commands and a separate label-blind proposal for 12 additional frozen-training IDs (including four cohort-4 IDs) are in [scaleup_plan.md](scaleup_plan.md). No BDFs were downloaded.

The isolated proposed adapter implements `process(data_dir: Path, out_dir: Path) -> None` for a pinned prepared feature bundle and a real P001 rest-only smoke check. The local sample cannot test emotion modeling. Raw `/data` manifest extraction and final output/inference integration remain explicit next steps. Shared process/workflow/keys were not changed. See [submission_integration_plan.md](submission_integration_plan.md).

Recommended next action: review the direct H1 design and target-blind coverage proposal, confirm quota, then request approval for the fixed 25-ID acquisition. Freeze a larger training-only development manifest before inspecting new model results; retain reserved groups untouched. Do not invest in a more complex EEG model or declare a physiology effect on this evidence.

## Reproducibility and checks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/development/phase4a_run.py
.venv/bin/python scripts/development/phase4a_scaleup.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s scripts/development -p 'test*.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/development/phase4a_adapter.py --data sample --out reports/phase4a/interface_sample
.venv/bin/python scripts/development/phase4a_report.py
.venv/bin/python scripts/development/phase4a_check.py
```

[checks_internal.json](../phase4a/checks_internal.json) records paired-row/fold/metric verification, private file permissions, legacy-prediction reproduction and protected-file/index hashes. Unit tests and real interface logs are in `reports/phase4a/`. No reserved scoring, GPU jobs, merge, rebase, commit, push, threshold/window changes or shared submission modifications occurred. All participant-level outputs remain local and owner-only. Historical Phase 3/3.5 reports/results are preserved. All 30 tests pass (15 development, 11 feature, 4 split tests). The AST-only graph update reports 352 nodes / 961 edges / 10 communities, with 23 unsupported files excluded; it is a code map, not complete binary/document coverage.

Detailed evidence: [incremental_value.md](incremental_value.md), [model_complexity.md](model_complexity.md), [missing_modality_strategy.md](missing_modality_strategy.md).
'''
    (out/'phase4a_decision.md').write_text(decision)
    print('Rendered six Phase 4A reports; no per-participant IDs in report prose.')


if __name__=='__main__':render()
