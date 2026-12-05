# Reproduce the combined analysis

The two parent research sources are Team 11's Level 2 branch at `2a9995041ac5536ec13613527d8f6cc677bb0228` and Louis's Question 1 at `f9bbe7133dd0d12d35ad0eea7a34d1d98c0e1a69`. The two feature branches are preserved. The integration imports the original analysis scripts and retains Louis's historical runner as `analysis/louis_process.py` for provenance. The existing root `process.py` remains the organizer's bounded rest QC entrypoint on this branch. Use the separate CPU Level 1 modules below for the research workflow. The archived runner is not the primary research extractor because it includes unverified ECG and eye channels and a different trial pairing rule. `analysis/panel.py` and `analysis/individual.py` preserve historical diagnostics. The integrated evaluation uses `analysis/level1.py`.

Install `analysis/requirements.txt` in a CPU environment. Set `OPENBLAS_NUM_THREADS=2` and `OMP_NUM_THREADS=2`. Set `workspace` to an authorized workspace containing the pinned corpus, original analyses and split records, and `out` to its `reports/team_integration` directory. Put private caches in `out/private`.

1. Use the pinned inventory and an explicitly authorized Hub account. `python analysis/acquire_level1_media.py "$workspace/data/remote_files.json" "$out/private/media"` verifies every MP4 by byte count and SHA-256. It acquires video only.
2. Run `python analysis/sensory_replay.py "$out/private/media/videos" "$out/private/sensory_10.25_internal.csv" --seconds 10.25` and the equivalent command with suffix `8` and `--seconds 8`. The primary extractor and its sensitivity share formulas. These files are private.
3. Run `python analysis/compact_verified.py "$workspace" "$out/private"`. It uses the frozen authorized manifest, cached timing decisions and the original metadata and BDFs. No reserved recordings enter this replay. The 1–9 s EEG window calls Louis's original regional PSD routine. Respiration and GSR come from the already quality-screened cache.
4. Run `python analysis/level1.py "$workspace" "$out"` for the matched aggregate tables and theme-clustered inference. Use `python analysis/render_level1.py "$out/level1_results.json" paper` to rebuild paper tables and figures. Render the paper from the `paper` directory with a LaTeX toolchain.
5. The release-wide ratings-only replay is separate. Set `common.OUT`, `common.FIG` and `common.TAB` to an independent output directory and call `ratings.main(Path('.../labels_train.csv'))`. Keep the author scripts and original outputs. The historical table reproduces byte for byte under this replay.

Do not rerun or retune Level 2. Keep private media, raw ratings, row-level feature and sensory tables, names of stimuli, and donor assignments in controlled storage. [Dataset-use agreement](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion)

## Frozen aggregate verification and presentation

The measured Level 1 comparison and Level 2 stopping decision are final. To verify the archived aggregates, check `docs/team_integration/SHA256SUMS`. You can render the Level 1 tables from the saved `level1_results.json` using `analysis/render_level1.py`, with no model fitting. The manuscript includes the unmodified frozen Phase 6 interval figure. The presentation renderer requires Python, `python-pptx`, `reportlab`, Pillow, and `pdftoppm`.

```bash
python presentation/build_deck.py paper/figures presentation/narration.md out/presentation
```

All 66 repository CPU tests passed at finalization. The organizer's sample command wrote one `rest_quality.json` summary. The hosted workflow is manually dispatched. Local sample success verifies the entrypoint and bounded rest QC only. Full hosted execution and Level 1 or CDRA scoring through the organizer runner were outside this check.

## Release communication

The [contribution matrix](contribution_matrix.md), [methodology audit](methodology_audit.md) and [related work](novelty_and_related_work.md) distinguish historical V1, reused development evaluations and the held-theme study. Render the paper with Tectonic from the paper directory. The checked-in framework and session-retrieval figures are submission assets. The latter can be regenerated with `presentation/release_figures.py` from the saved authorized Phase 5 probe aggregate. The ten-slide deck and four separate backup slides use the saved figures. Use `presentation/build_backup.py out/Team11_Jury_Backup_Slides.pdf` to rebuild the backup slides after creating the output directory.
