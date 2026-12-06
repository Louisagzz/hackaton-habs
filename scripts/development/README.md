# Level 2: cross-day individual prediction

Code of the six development phases summarized in [docs/research](../../docs/research/README.md). The question: does physiology improve the prediction of a participant's later-day arousal rating beyond the video and their previous ratings? The phases ran in order; each one fixed its rules before scoring.

| Phase | Scripts | Content |
|---|---|---|
| 1 · Design and references | `crossday_design.py`, `crossday_full_design.py`, `crossday_extract.py`, `crossday_pilot_alignment.py`, `crossfit.py`, `habs_crossday_baseline.py`, `gsr_audit.py`, `planning.py`, `check.py` | Day-1/day-2 query design, window extraction, stimulus and ratings baselines, GSR calibration audit |
| 2 · CDRA and architectures | `crossday_linear.py`, `crossday_full_linear.py`, `crossday_neural.py`, `crossday_full_neural.py`, `crossday_benchmark.py`, `crossday_figures.py`, `crossday_full_figures.py`, `habs_architecture_*.py` | Cross-Day Residual Adaptation (linear and neural) and five adapted EEG encoders |
| 3 · Shrinkage and external benchmark | `habs_generalization*.py`, `habs_rest_covariance.py`, `emoeeg_*.py`, `research_phase3_*.py` | Physiological residual shrinkage, rest covariance, EmoEEG-MC reconstruction and selection-bias diagnostic |
| 4 · Representations | `habs_representation_*.py`, `habs_labram.py`, `habs_embedding_information.py`, `phase4a_*.py`, `phase4b_*.py` | Band, region and connectivity features, frozen LaBraM embeddings, ablations |
| 5 · Adaptation and rest conditioning | `habs_phase5_*.py` | Participant-fold protocol, LaBraM partial tuning, rest conditioning, alignment controls |
| 6 · Final decomposition | `habs_phase6.py`, `habs_phase6_variance.py`, `habs_phase6_figures.py` | Rest versus evoked corrections with a predefined stopping rule |
| Tools | `report.py`, `crossday_portable.py`, `requirements.txt`, `phase4a_requirements.txt` | Report generation, portable rest check used by `process.py`, dependencies |
| Tests | `test_*.py` | Synthetic-data tests of splits, leakage guards and scoring |

The model fits read authorized private inputs (recordings, row-level ratings, frozen participant assignments) that stay out of Git. Only aggregate results are committed, in `docs/research/`.

```bash
python -m pip install -r scripts/development/requirements.txt
python -m unittest discover -s scripts/development -p 'test_*.py'
python scripts/development/crossday_portable.py --data-dir sample --out-dir out/portable --sample
```
