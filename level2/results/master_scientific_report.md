# Cross-day prediction of self-reported arousal in HABS

Team 11 · Phases 1–6 · Aggregate manuscript for release review · 4 December 2026

## Abstract

We asked whether physiological measurements improve next-session predictions of self-reported arousal after accounting for the video and a participant’s previous ratings. We combined a release and timing audit, a frozen cross-day benchmark, external benchmark reconstructions, physiological representation probes and matched incremental-value tests. The historical reserved V1 comparison covered 19 participants and 742 queries. Neural cross-day residual adaptation scored 1.6510 participant-macro MAE on the 1–9 scale, compared with 1.6604 for prior ratings plus stimulus and 1.6516 for stimulus alone. The paired change versus ratings was −0.0094 [−0.0490, +0.0340]. On the later source-only panel of 61 participants and 2,416 queries, five Phase 5 model modifications improved their corresponding neural controls after simultaneous correction, while none established improvement over ratings. In Phase 6, the best new EEG point estimate came from rest alone, with MAE 1.571220 versus 1.572667 for ratings. The simultaneous 95% difference interval was [−0.01150, +0.00861]. None of five prespecified EEG models met the stopping rule. Physiological representations carried substantial session information, and trial-alignment controls did not establish consistent trial-specific information beyond the stimulus and ratings references. The evidence supports a bounded negative result for these protocols.

## 1. Research question and hypotheses

**Can recordings available by prediction time improve a participant’s next-session arousal prediction beyond a training-fit stimulus expectation and a small set of their previous ratings?** The outcome was a reported arousal value after viewing a video. The physiological models use at most the waveform window and calibration history permitted by each protocol. Most query clips were evaluated within a catalog shared with source participants, even when clips were new to the query participant. Sensitivities that held clips out of source fitting address a separate stimulus-generalization question.

| Hypothesis | Operational test | Consolidated finding |
|---|---|---|
| Previous ratings carry a personal tendency that survives a recording-day change | Compare the shrunken previous-day offset with the same stimulus reference on identical queries, and compare equal-budget previous-day and same-day offsets where both are eligible | Several development estimates favored ratings. The size of the gain depended on dose and eligibility. The historical reserved V1 panel did not show a corresponding benefit at ten ratings |
| Physiological features add value beyond both reference models | Compare physiology on the same IDs and queries against stimulus and stimulus plus ratings, using paired ID uncertainty | No reliable positive result reached the final criterion |
| A session-level correction is more recoverable than a trial-specific correction | Contrast rest-only and evoked corrections, estimate training-fold session variance, and break trial or rest alignment while retaining stimulus and ratings | Neural controls were sensitive to rest and session normalization. Phase 6 did not establish predictive value for either isolated component |
| Apparent region, band or transfer gains persist under stricter controls | Change dimensions and scalp subsets, audit high-frequency proxies, preserve trial groups and rerun benchmark comparisons with source-only selection | Central and low-gamma effects were sensitive to the protocol. External benchmark accuracy also depended on implementation and model-selection scope |

These questions summarize a staged program. Earlier hypotheses and experiments were exploratory. The Phase 6 model family and decision threshold were specified for that final development analysis.

## 2. Data and evaluation

The pinned HABS release is pseudonymised and governed by a research-use agreement. Phase 1 inspected local sample recordings and distinguished stored duration from valid samples and nominal rates from verified timing. The initial local sample comprised four signal files spanning curated and preprocessed artefact/rest recordings, with no locally available training annotation tables at that point. The preprocessed sample had 62 EEG channels plus ECG, GSR and respiration at nominal 1 kHz. Later waveform extraction used verified 998, 999 and 1,000 Hz rates. Subsequent gates checked markers, window bounds, pre-video rest and modality quality. Unverified ECG scaling and eye alignment were excluded. [HABS dataset card and terms](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion)

The parallel release-level audit found 27,221 numeric valence–arousal pairs from 317 annotation IDs across 252 observed videos. Cohort-adjusted crossed models attributed 74.15% of conditional valence variance and 31.58% of conditional arousal variance to video intercepts. Of the 27,221 rating pairs, 20,190 (74.17%) matched the event and signal-window criteria in that audit. These are release-specific, descriptive quantities. The release-wide join did not apply the full physiological modeling eligibility rules. Video-associated variation motivates a stimulus reference. The crossed estimates cannot establish a causal effect or predict performance on new clips.

### Evaluation populations

| Population | Primary support | Interpretation |
|---|---:|---|
| Metadata-matched ratings sensitivity at ten ratings | 87 IDs / 3,455 later-day queries | Leave-one-ID-out within frozen training. No waveform requirement for this calibration comparison |
| Metadata-matched ratings sensitivity at twenty ratings | 85 / 2,530 | Fixed eligible query set for doses through twenty. The larger dose alters coverage |
| Annotation-only sensitivity at twenty ratings | 97 / 2,920 | Separate annotation-coverage panel |
| V1 held validation and reused Phase 2–4 development | 16 / 626 day-2 queries, k=10 | The full waveform development corpus had 87 fit and 21 validation IDs, 226 sessions and 9,966 windows. Some models selected settings on validation; Phase 3–4 reused these outcomes |
| Historical frozen V1 reserved score | 19 / 742 day-2 queries, k=10 | Scored after freezing V1. Eligibility reduced the 74 originally reserved IDs to 24 metadata-eligible IDs and then 19 primary IDs. Later phases did not use this score for model selection |
| Phase 5–6 source-only participant-fold panel | 61 / 2,416 day-2 queries, k=10 | Held outer IDs come from the frozen source population of 87 IDs and 7,953 rows. One fixed inner holdout per outer fold. Previously investigated source population |
| Phase 6 GSR-available panel | 46 / 1,872 day-2 queries, k=10 | Complete matched rest and evoked GSR plus EEG and respiration. Comparisons use this panel’s own references |
| EmoEEG-MC cross-context reconstruction | 54 complete participants from 60 enrolled | Classification transfer between imagery and video, in both directions. Accuracy and balanced chance apply to this benchmark |

Different participant sets, outcomes, modality gates and query distributions lead to different absolute errors. Reuse of the 16-ID panel and later overlap with historically studied source IDs prevent pooling estimates as independent replications. The historical V1 reserved score is a frozen single-system holdout result. The overall program and the later model family have no independent confirmation.

We defined the stimulus expectation using shrinkage from video to theme to the fit-population mean. The individual rating offset summed the first k eligible previous-day rating residuals divided by k + 5. Same-day comparisons used an earlier prefix of the later-day session with the same query identities. Physiological residuals used source-fit or cross-fitted nuisance estimates under each phase’s protocol. Participant-macro MAE averages per-ID errors on the 1–9 scale after clipping model predictions. Paired ID bootstrap intervals summarize fixed predictions on the observed panel and catalog. Simultaneous intervals refer to declared comparison families. Phase 5 reports pooled RMSE, whereas Phase 6 also reports participant-macro RMSE.

## 3. Main experimental results

| Stage and matched panel | Reference MAE | Candidate MAE | Paired contrast and interpretation |
|---|---:|---:|---|
| Early metadata-matched ratings study, 85 / 2,530, k=20 | Stimulus 1.5528 | Prior day 1.5176, same day 1.4902 | Same day minus prior day −0.0274 [−0.0790, +0.0265]. Prior-day minus stimulus −0.0351 [−0.0795, +0.0061] on this panel |
| V1 development, 16 / 626 | Ratings 1.2626 | Neural CDRA 1.2636 | The gain against stimulus (1.3160) was already captured by the rating prior |
| V1 reserved, 19 / 742 | Ratings 1.6604 and stimulus 1.6516 | Neural CDRA 1.6510 | Versus ratings −0.0094 [−0.0490, +0.0340]. Neural fusion scored 1.6410 as a descriptive point estimate |
| Phase 2 architecture adaptation, 16 / 626 | Ratings 1.2626 | TSMMF-inspired residual + ratings 1.2557 | −0.0069 [−0.0472, +0.0330]. The same validation panel informed stopping |
| Phase 3 shrinkage, 16 / 626 | Ratings 1.2626 | Pooled rich EEG with fixed learned weight 1.2607 | [−0.0073, +0.0034]. Distance-gated variant scored 1.2630 |
| Phase 3 covariance, 16 / 626 | Ratings 1.2626 | Unaligned 1.2725; rest-aligned 1.2763 | Rest-aligned versus ratings +0.0137 [−0.0034, +0.0346]. Both learned zero added weight in source-fold shrinkage |
| Phase 4 representation readout, 16 / 626 | Ratings 1.2626 | Low gamma 1.2528; LaBraM 1.2602 | Low gamma −0.0098 [−0.0334, +0.0138]; LaBraM −0.0024 [−0.0393, +0.0344]. Simultaneous intervals |
| Phase 5 source-only folds, 61 / 2,416 | Ratings 1.572667 | Quality-aware rest 1.561024 | −0.01164 [−0.04275, +0.01947], simultaneous |
| Phase 6 source-only folds, same 61 / 2,416 | Ratings 1.572667 | Rest EEG 1.571220 | −0.001448 [−0.01150, +0.00861], simultaneous |
| Phase 6 complete-GSR panel, 46 / 1,872 | Ratings 1.547533 | Respiration + GSR rest 1.541272 | −0.00626 [−0.01648, +0.00376], exploratory paired interval |

The historical V1 alignment diagnostic favored aligned over short-block-misaligned neural CDRA by −0.0086 [−0.0166, −0.0021]. This tested sensitivity to trial correspondence under the V1 model and shuffle procedure. It coexists with an uncertain difference against ratings on the same panel. Phase 4’s 46-contrast family covered 23 physiological representations against two references. Each representation had a simultaneous interval covering zero against at least one reference. Its shifted-feature full-spectrum control scored 1.2636 versus 1.2652 for aligned full-spectrum EEG, and the smallest Holm-adjusted p-value over 24 prediction-shift tests was 0.216. All 16 Phase 5 primary temporal alignment tests had Holm-adjusted p = 1.0. The evidence across protocols does not establish a stable increment from trial alignment.

## 4. Resting state, scalp regions and high frequencies

Phase 4 measured 65.16% session retrieval for stimulus-adjusted LaBraM embeddings on a 45-session probe (95% interval 59.00–71.38%), versus 21.74% cross-day participant retrieval on a separate 21-choice probe (11.70–32.77%). These were different probe tasks with different choice counts. They show strong session structure under the respective readouts. In Phase 5 the matched task embedding’s same-session retrieval fell from 47.73% to 3.93% after past-session normalization. This provides evidence that the processing suppressed information used by that probe. Session signatures can reflect physiological state, recording conditions or both. The probes do not adjudicate those sources.

Phase 5 trained 96 neural fits across 16 recipes, three outer participant folds and two seeds. Each outer fold had one fixed inner holdout, an epoch cap of nine and inner participant-macro MAE for checkpoint selection. The LaBraM experiments used cached early states, with selective fine-tuning on the last two blocks or low-rank attention adaptation in the final block. Neither condition evaluates full end-to-end retraining. The evaluation archive contains 9,450 scoring cells across repeated models, panels and budgets, with 57 non-reference recipes or diagnostics.

| Phase 5 comparison, 61 / 2,416 | Result |
|---|---|
| Task-only LaBraM + ratings | MAE 1.602389 |
| Rest concatenation + ratings | MAE 1.561354 |
| Quality-aware rest + ratings | MAE 1.561024 |
| Quality-aware few-shot | MAE 1.560732, separate simultaneous comparison family |
| Quality-aware rest versus task-only | −0.04136, simultaneous 95% [−0.07207, −0.01066] |
| Rest-only attribution | MAE 1.569788 |
| Past-trial-adjusted evoked attribution | MAE 1.572093 |
| Rest-residualized task attribution | MAE 1.581562 |

Rest concatenation, quality-aware rest, FiLM, past-session normalization and full patch attention all improved their respective neural controls in the component family. This establishes that neural model design affects error within these control comparisons. A plausible interpretation is that rest helps the task model account for session-dependent feature shifts or suppress harmful corrections. The task-only neural reference already performed worse than ratings. Recovering that loss can give a sizable neural-control contrast while leaving little dependable improvement over a shrunken rating offset. The observed head-to-head intervals and the Phase 6 session-average diagnostic support that distinction. They do not establish which recording or physiological factor accounts for the control gains.

**Central electrodes.** Phase 4’s refitted central omission increased full-spectrum-model MAE by 0.0156 [0.0020, 0.0292], simultaneous across nine omissions. The full model was slightly worse than ratings alone. Phase 5 used different participant folds and repeated omissions across 8, 24 and 48 PCA dimensions, separate FC/C/CP groups and matched-size omission controls. Omitting the broad central region changed MAE by −0.0105 [−0.0216, +0.0001] at 24 dimensions and −0.0100 [−0.0191, −0.0019] at eight dimensions, ordinary exploratory intervals. Central-only models did not reliably improve over full spectrum. Changing channels changes the fitted representation, including its PCA basis and signal mix. The reversal and dimension dependence limit the result to the original development ablation and cannot localize a cortical source.

**Low gamma.** The 30–45 Hz Phase 4 readout had the lowest point estimate in its adjusted-plus-ratings family, but its simultaneous interval included zero. In Phase 5, gamma-only, artifact-adjusted gamma and gamma excluding peripheral electrodes differed from the matched 24-component full-spectrum readout by about −0.0016 MAE each, with all three paired intervals crossing zero. A high-frequency artifact proxy had a more favorable point estimate relative to full spectrum (−0.0080 [−0.0297, +0.0129]), also inconclusive. These scalp and broadband proxies cannot uniquely distinguish muscle contamination from neural activity. The follow-up supports uncertainty about the original effect and its source.

## 5. External benchmark reproduction and transfer

External tasks differed from HABS in outcome, normalization, trial structure and evaluation unit. The Phase 1 reproduction audit separated author-artifact replay, executable smoke checks and numerical refits. Four released EEGEmoLib SEED configurations passed constructor and shape checks. Missing authorized inputs and unresolved runner details prevented a Table 8 refit. DEAP DIVE’s released scaleogram-file folds and batch-averaged multi-output RMSE differ from HABS participant-grouped arousal scoring. Authorized DEAP data were unavailable for a refit. The qEEG author table generator regenerated 19 tables from committed results. Its participant-independent DEAP trial-level arousal cell was 0.44015 ROC-AUC in the released artifact versus 0.447 in the article. The historical audit did not establish the version or implementation reason for this difference. [SEED methods paper](https://doi.org/10.1093/nsr/nwag460) · [DEAP DIVE source](https://gitlab.kit.edu/kit/aifb/ATKS/public/AutoSMiLeS/DEAP-DIVE) · [qEEG study](https://doi.org/10.3390/s26175327)

REFED’s pinned annotation request returned HTTP 403 during authorized historical preflight. There is no local numerical refit. The paper’s three five-trial folds differ from the demo’s single-trial holdouts, and the exact EEG-only preprocessing, fusion configuration and Table 5 selection pathway were unresolved. The HABS TSMMF-inspired model adapted the EEG-side design for scalar output. It does not provide an estimate of REFED performance. [REFED paper and appendix](https://papers.neurips.cc/paper_files/paper/2025/file/2bf0ed7c35d9d84128e7f7c72ab76402-Paper-Datasets_and_Benchmarks_Track.pdf) · [author code](https://github.com/REFED-dataset/REFED-codes)

| EmoEEG-MC DE classification task | Published L1 | Reconstructed L1 | Source-only L1 | Published L2 | Reconstructed L2 | Source-only L2 |
|---|---:|---:|---:|---:|---:|---:|
| Same participant, binary | 66.7% | 50.14% | 50.65% | 57.6% | 49.92% | 50.17% |
| Same participant, seven classes | 28.9% | 14.55% | 15.10% | 20.8% | 14.87% | 15.06% |
| Held participant, binary | 60.5% | 52.31% | 51.68% | — | 51.06% | 51.35% |
| Held participant, seven classes | 21.5% | 13.80% | 15.00% | — | 14.54% | 15.23% |

All 240 pinned DE and PSD derivative files were verified historically. After the recovery audit, the 54 complete participants supported the 48-condition matrix. The reconstructed protocol used chronological adaptive normalization and linear dynamical system smoothing. The source-only version used fit-only scaling and per-trial causal initialization. The released illustrative notebook uses default L2 and a scored-fold C choice in its example loop. Exact Fig. 8 analytic inclusion, caller, normalization scope, C selection and aggregation remained unresolved. The resumed L2 held-participant grid also used mixed solver provenance for the same squared-hinge objective, with numerical differences at high C. Seven-class L1 convergence warnings persisted in the full matrix. [Xu et al., Scientific Data, 2025, Fig. 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC12229444/) · [OpenNeuro v1.0.7](https://openneuro.org/datasets/ds005540/versions/1.0.7)

In a separate 12-participant matched diagnostic, choosing C on the scored target raised L1 accuracy by 13.14 percentage points for binary classification (95% interval 10.08 to 15.83) and 8.38 points for seven classes (6.28 to 10.92). After eliminating convergence warnings by raising the iteration cap, the effects were 13.14 and 7.66 points. Target selection also inflated accuracy after whole-trial label shuffling. The exercise demonstrates a selection mechanism under our implementation. It supplies no evidence that the paper used that procedure. Differences in analytic inclusion, tuning, preprocessing, aggregation and convergence remain plausible. The source-only transfer variants stayed close to chance, and the exploratory seven-class DE few-shot gain was not reproduced in PSD.

## 6. Final decomposition and stopping rule

Phase 6 separated stimulus expectation, participant rating tendency, rest-based session adjustment and evoked trial adjustment. Rest models fit one residual mean per source session. Evoked models fit within-session-centered training targets and used only a completed query waveform and earlier completed windows at prediction time. Held outcomes entered only evaluation. GSR complete-case comparisons used their own matched panel and leave a selection limitation. Candidate GSR peaks were short-window descriptors, with no event-locked attribution. No verified breath rate was available from the short respiration windows.

The predefined gate required simultaneous upper 95% bounds below −0.05 MAE points versus both stimulus and ratings across five candidate models. A trial-specific claim also required favorable alignment evidence. The 0.05 margin was an analysis choice with no clinical validation.

| Phase 6 primary model | Macro MAE | Macro RMSE | Mean within-ID Spearman | Simultaneous Δ vs stimulus | Simultaneous Δ vs ratings |
|---|---:|---:|---:|---|---|
| Stimulus | 1.59453 | 1.88887 | 0.5334 | — | — |
| Stimulus + ratings | 1.57267 | 1.87339 | 0.5334 | — | — |
| Ratings + rest EEG | 1.57122 | 1.87568 | 0.5334 | [−0.09081, +0.04419] | [−0.01150, +0.00861] |
| Ratings + evoked EEG | 1.57644 | 1.88118 | 0.5270 | [−0.08397, +0.04779] | [−0.00261, +0.01015] |
| Pooled ridge | 1.57267 | 1.87339 | 0.5334 | [−0.08780, +0.04407] | [0, 0] |
| Separate rest and evoked | 1.57655 | 1.88395 | 0.5260 | [−0.08522, +0.04925] | [−0.00725, +0.01501] |
| Quality-weighted rest and evoked | 1.57686 | 1.88418 | 0.5272 | [−0.08489, +0.04953] | [−0.00677, +0.01515] |

Pooled ridge chose zero correction in all folds. Rest EEG left session-average residual MAE effectively unchanged at 0.6410. Evoked EEG increased within-session residual MAE from 1.3851 to 1.3908. Trial shifts and rest reassignment gave one-sided p = 0.663 and 0.269. Training-only REML assigned 1.7–2.5% of raw conditional arousal variance to session, rising to 6.9–12.3% after cross-fitted stimulus and prior ratings adjustments. These are ranges across overlapping fit blocks. The adjusted fractions refer to a smaller residual variance pool and are not directly comparable in magnitude to the raw fractions. On the full matched panel, adding respiration to the separate EEG model changed MAE by −0.00175 [−0.00475, +0.00099]. On the GSR panel adding GSR to EEG + respiration gave +0.00037 [−0.00242, +0.00340]. No candidate met the gate. The completed program stops here.

## 7. Inference limits and contribution

The target is subjective self-report with day-to-day measurement variability. Phase 5 recovered no usable same-person exact-video repeat across days. The 1,945 theme-matched comparisons across 81 IDs yielded participant-macro mean absolute day difference 1.4203 and mean within-ID rank correlation 0.5461. Theme matching confounds day-to-day differences with within-theme stimulus variation, so these numbers are neither test–retest reliability nor an irreducible model-error estimate.

Participant-ID bootstraps do not propagate training, cohort, catalog or cross-cohort identity uncertainty. Primary panels favor participants with paired sessions, usable ratings, valid timing and sufficient calibration. Rest and peripheral coverage are selective. Some earlier exploratory scores used data that also informed modeling or stopping, and the later source-only folds do not replace a new study. Classifier retrieval, anatomical attribution, physiological causation and emotion decoding each require stronger evidence than the saved comparisons supply.

The contribution is the controlled evaluation of incremental physiology on matched cross-day queries. It documents when physiological representations carry session information, what changes when the trial correspondence is disrupted, and why a small improvement over an EEG comparator need not survive a strong stimulus-and-ratings reference. The consistency of that limitation across methods and panels motivates publishing the negative result with the protocols and uncertainty visible. This manuscript asserts neither a state-of-the-art result nor a validated novel architecture.

## Selected methods references

- Koelstra et al. DEAP, a database for emotion analysis using physiological signals. IEEE Transactions on Affective Computing, 2012. [DOI](https://doi.org/10.1109/T-AFFC.2011.15)
- Alday. How much baseline correction do we need in ERP research? Psychophysiology, 2019. [Author manuscript](https://pure.mpg.de/pubman/item/item_3151193_4/component/file_3228427/Alday_2019_How%20much%20baseline%20correction%20do%20we%20need%20in%20ERP%20research.pdf)
- Ahmed et al. Baseline removal for subject-independent EEG emotion classification. Bioengineering, 2023. [DOI](https://doi.org/10.3390/bioengineering10010054)
- Jiang, Zhao and Lu. Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI. ICLR, 2024. [Preprint](https://arxiv.org/abs/2405.18765)
- Vinck et al. An improved index of phase synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. NeuroImage, 2011. [PubMed](https://pubmed.ncbi.nlm.nih.gov/21276857/)
