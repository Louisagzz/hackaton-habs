# HABS Team 11 — Cross-day prediction of self-reported arousal

The [team integration](docs/team_integration/README.md) adds a separate population-level sensory and physiology study on held-out video themes. The original six-phase individual study remains below.

Does physiology available by prediction time improve next-session arousal prediction beyond a video or theme reference and a few of the participant’s previous ratings? Session and stimulus signatures can make an EEG model look predictive even when its trial-aligned information adds little. We studied that distinction with matched queries, population-level and personalized references, and explicit alignment controls.

**Result.** Rest conditioning improved several neural comparators. It did not establish incremental value over previous-day ratings. On the frozen Phase 6 panel of 61 participants and 2,416 queries, ratings scored 1.572667 participant-macro MAE and rest EEG scored 1.571220. The simultaneous 95% difference interval was [−0.01150, +0.00861]. None of five candidates met the Phase 6 gate against both stimulus and ratings. The program stopped at Phase 6.

[Master scientific report](docs/research/master_scientific_report.md) · [Evaluation tables and figures](docs/research/README.md) · [Reproducibility and attribution](docs/research/reproducibility.md)

## Data access

Read [DATASET.md](DATASET.md) for recording layout and event timing. Apply for authorized research access through the [HABS dataset card and data-use agreement](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion). Use the pinned snapshot listed in the reproducibility index. Keep recordings, clips, row-level annotations, frozen participant assignments, features, predictions and trained checkpoints in controlled local storage. The existing organizer fixture in `sample/` supports a rest-only smoke check.

## Research phases

| Phase | Scope |
|---|---|
| 1 | Signal and annotation audit, timing and modality-quality controls, external author-artifact verification and baseline context |
| 2 | Cross-day architecture adaptations and first external reconstructions; historical frozen CDRA V1 serves as a separate matched benchmark |
| 3 | EmoEEG-MC context and selection-bias diagnostics, and HABS physiological residual shrinkage |
| 4 | EEG bands, scalp regions, covariance, connectivity and frozen representations including LaBraM |
| 5 | LaBraM adaptation, rest conditioning, source-only participant-fold evaluation and alignment controls; the parallel descriptive audit characterizes release coverage and stimulus structure |
| 6 | CPU rest and evoked residual decomposition with modality-matched panels and a predefined stopping rule |

The historical V1 reserved score (19 participants, 742 queries), reused 16-participant development panel and 61-participant source-fold panel have different eligibility and outcomes. Compare models within each matched panel. The endpoint is a subjective arousal rating on a 1–9 scale. Grouped participants, training-fit preprocessing and prior-day calibration constrain the evaluation. Relative neural improvements do not establish emotion decoding or independent confirmation. The external report distinguishes an exact artifact replay, a protocol reconstruction and an architecture adaptation.

## Repository layout and local execution

| Path | Purpose |
|---|---|
| `scripts/eda/` | Dataset metadata, timing, annotations and release-level statistics |
| `scripts/features/`, `scripts/validation/` | Window extraction, signal quality, baselines and participant split checks |
| `scripts/development/` | Cross-day benchmarks, neural comparisons, external reconstructions and residual experiments |
| `docs/research/` | Scientific synthesis, aggregate comparison tables, selected figures and provenance notes |
| `process.py` | Organizer two-argument entrypoint for an aggregate rest-window quality check |

Use Python 3.12. Install `requirements.txt` for the CPU runner or `scripts/development/requirements.txt` for the tabular research environment. Historical neural and foundation runs also used separately provisioned PyTorch and upstream checkpoints. Those original weights and caches are outside Git.

```bash
python -m pip install -r requirements.txt
python -m pip install 'habs-hack @ git+https://github.com/HABS-BRAIN/habs-hack@main'
habs run --data ./sample --out ./out
```

The runner reads an existing local dataset directory and writes `rest_quality.json` into an independent output directory. It checks up to three processed rest sessions with the existing HABS quality code. The checked-in sample has no labeled video waveform, so the smoke test verifies the interface and bounded extraction. Full hosted execution and CDRA inference were outside this check. See the [reproduction index](docs/research/reproducibility.md) for CPU tests and historical scope.

The organizer workflow remains manual. Its team credential is supplied by the repository’s `HABS_KEY` secret. Submission requires an explicitly approved workflow run.
