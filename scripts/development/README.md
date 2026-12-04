# Training-only physiology research tools

Use the pinned environment from this directory:

```bash
uv pip install --python .venv/bin/python -r scripts/development/requirements.txt
uv pip check --python .venv/bin/python
```

The active workflow uses explicit private inputs. It never requires participant
IDs in source code. Dataset revision, frozen participant assignments, preprocessing
and the +1..+9 second primary window must remain fixed. No ECG, gaze or pupil
predictors are used. Keep all data, private configurations, predictions and reports
outside public Git; the repository ignores `data/`, `reports/` and `out/`.

Run synthetic tests and the public sample interface:

```bash
.venv/bin/python -m unittest discover -s scripts/eda -p 'test*.py'
.venv/bin/python -m unittest discover -s scripts/features -p 'test*.py'
.venv/bin/python -m unittest discover -s scripts/development -p 'test*.py'
.venv/bin/python -m unittest discover -s scripts/validation -p 'test*.py'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/development/phase4b_adapter.py --data sample --out out/sample
```

The public sample is rest/artefact only. Its output is bounded-channel feature/QC
sanity, not an emotion-model score. Shared `process.py` is unchanged; the isolated
adapter implements the same `process(data_dir: Path, out_dir: Path) -> None`
function. It writes only to the supplied output directory and does no acquisition.

For real prepared features, provide `out_dir/run_config.json` with `mode=prepared`,
`revision`, relative `feature_path` under `data_dir`, `feature_sha256`, and explicit
private `scope_path`/`scope_sha256`. The scope JSON contains `revision` and
`training_ids`. Current code permits only the existing five development IDs;
updating the approved private scope after authorized expansion is a separate step.
It does not silently fit every participant marked train. Outcomes are numeric 1–9;
`TESTSUBJECT`, missing and invalid targets are excluded. It saves JSON coefficients,
imputation/scaling/category parameters and dependency/source provenance.
`predict_parameters` and `predict_artifact` reload that representation without
pickle and without accessing targets. There is no automatic reserved evaluation.

For bounded raw extraction, use `mode=extract`, explicit `manifest_path`/
`manifest_sha256`, `split_dir`, hashes for the participant/video/joint split CSVs in
`split_sha256`, and the same scope. Set `session_offset`, `max_sessions` (default 2),
`max_trials_per_session` (default 120), and optional `existing_table` and
`fit_after_extract`. Every BDF/map/metadata path must be allowlisted and size-valid.
The adapter reads one channel/window at a time and preserves excluded annotation
rows and reasons. A merged output is written to a new location; historical inputs
are never overwritten. Use successive batches and the preceding feature table as
`existing_table`. Reprocessing a batch is idempotent; changed features are rejected.

The standalone extractor is also available:

```bash
.venv/bin/python scripts/features/expansion.py --help
```

For paired participant-disjoint development, use explicit `--features`, `--scope`
and a new `--out` directory with `phase4b_evaluate.py`. `--include-valence` enables
the prespecified secondary target. Inner tuning uses only outer fitting groups;
paired errors, participant-macro MAE, coverage and fold decisions stay private.
Fixed alpha is 100, the inner grid is 0.1/1/10/100/1000, and normalized models are
secondary ablations. Four/five independent groups do not support scientific claims.

Acquisition is separate from extraction. `scripts/eda/download_pilot.py` defaults
to a dry run, explicitly skips correct local sizes without contacting the Hub, and
preserves mismatches for review. `--download` additionally requires an authorization
JSON with institutional storage approval, verified quota, the exact manifest hash,
pinned revision and sufficient approved bytes. Never create approval evidence on
behalf of the storage authority. Resume is guaranteed at completed-file boundaries independently of Hub cache
metadata. The installed Hub library uses process-unique temporary files and
removes them on failure; an interrupted file may restart from byte zero. No broad dataset download
is needed for an official read-only `/data` mount.

Historical `run.py`, `population.py`, `pilot.py`, `crossfit.py`, report generators
and Phase 3/3.5/4A checks retain their original local-layout role. They may require
historical private artifacts and exact old source/index hashes. Do not rerun them
to overwrite an earlier result. `phase4a_run.py` now takes its private scope via
`HABS_DEVELOPMENT_SCOPE`; use the explicit-input Phase 4B evaluator for new runs.
An old provenance assertion after a legitimate source checkpoint is not a failed
scientific result; record it separately and validate immutable outputs against the
new checkpoint. The root team requirements and submission workflow remain separate
until the team explicitly chooses integration.
