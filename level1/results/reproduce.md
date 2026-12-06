# Reproduce the combined analysis

The original research sources are [Team 11's Level 2 work](https://github.com/Louisagzz/hackaton-habs/tree/2a9995041ac5536ec13613527d8f6cc677bb0228) and [Louis Agazzi's Question 1 work](https://github.com/Louisagzz/hackaton-habs/tree/cbcb6c7140180822e6d4cb7f11c3d2588a45e614). The Question 1 content matches the locally recorded original tree at `f9bbe7133dd0d12d35ad0eea7a34d1d98c0e1a69`. The [submitted integration revision](https://github.com/Louisagzz/hackaton-habs/tree/71e33e7c71fe5dfbb5c66607331d48af52d9a7cb) preserves the combined work as it appeared at submission. Louis's original per-trial extractor is preserved in `level1/trial_physiology.py`. Use `level1/panel_physiology.py` for the integrated analysis, which uses the audited trial pairing and excludes unverified ECG and eye channels. The organizer's root `process.py` performs bounded rest quality control. The historical diagnostics live in `level1/prototype_panel.py` and `level1/prototype_individual.py`. The integrated evaluation uses `level1/evaluate_models.py`.

Install `level1/requirements.txt` in a CPU environment. Set `OPENBLAS_NUM_THREADS=2` and `OMP_NUM_THREADS=2`. Set `workspace` to an authorized workspace containing the pinned corpus, original analyses and split records, and `out` to its `reports/team_integration` directory. Put private caches in `out/private`.

1. Use the pinned inventory and an explicitly authorized Hub account. `python level1/download_videos.py "$workspace/data/remote_files.json" "$out/private/media"` verifies every MP4 by byte count and SHA-256. It acquires video only.
2. Run `python level1/video_features_replay.py "$out/private/media/videos" "$out/private/sensory_10.25_internal.csv" --seconds 10.25` and the equivalent command with suffix `8` and `--seconds 8`. The primary extractor and its sensitivity share formulas. These files are private.
3. Run `python level1/panel_physiology.py "$workspace" "$out/private"`. It uses the frozen authorized manifest, cached timing decisions and the original metadata and BDFs. No reserved recordings enter this replay. The 1–9 s EEG window calls Louis's original regional PSD routine. Respiration and GSR come from the already quality-screened cache.
4. Run `python level1/evaluate_models.py "$workspace" "$out"` for the matched aggregate tables and theme-clustered inference. Use `python level1/make_paper_tables.py "$out/level1_results.json" paper` to rebuild paper tables and figures. Render the paper from the `paper` directory with a LaTeX toolchain.
5. The release-wide ratings-only replay is separate. Set `common.OUT`, `common.FIG` and `common.TAB` to an independent output directory and call `ratings_structure.main(Path('.../labels_train.csv'))`. Keep the author scripts and original outputs. The historical table reproduces byte for byte under this replay.

Do not rerun or retune Level 2. Keep private media, raw ratings, row-level feature and sensory tables, names of stimuli, and donor assignments in controlled storage. [Dataset-use agreement](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion)

## Frozen aggregate verification

The measured Level 1 comparison and Level 2 stopping decision are final. To verify the archived aggregates, check `level1/results/SHA256SUMS`. You can render the Level 1 tables from the saved `level1_results.json` using `level1/make_paper_tables.py`, with no model fitting. The manuscript includes the unmodified frozen Phase 6 interval figure.

All 66 repository CPU tests pass. The organizer's sample command writes one `rest_quality.json` summary. The hosted workflow is manually dispatched. Local sample success verifies the entrypoint and bounded rest QC only. Full hosted execution and Level 1 or CDRA scoring through the organizer runner were outside this check.

## Related documents

The [contribution matrix](contribution_matrix.md), [methodology audit](methodology_audit.md) and [related work](novelty_and_related_work.md) distinguish historical V1, reused development evaluations and the held-theme study. Render the paper with Tectonic from the paper directory. The framework and session-retrieval figures are regenerated with `python shared/paper_figures.py <phase5 probe aggregate JSON> paper/figures`. The ten-slide deck and the four backup slides use the saved figures.
