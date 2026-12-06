# What Does Physiology Add?

**HABS Neuro-AI Hackathon 2026 · Team 11** — Louis Agazzi, Muhammad Qaisar, Ilyes Sais, Moncef Azzouz

HABS records the brain and body of a small panel watching a video. We ask whether those recordings tell us something about the emotional response that we could not already know from cheaper information.

| Level | Question | Information already available | Held out |
|---|---|---|---|
| **1 · Population** | Does a panel's physiology predict the mean arousal and valence of a new video? | Brightness, motion and sound of the video | Whole video themes |
| **2 · Individual** | Does a person's physiology predict their arousal rating on a later day? | The video and that person's previous ratings | Whole participants |

## Results in two sentences

- **Level 1** (244 videos, 84 themes): adding panel physiology to the audiovisual features lowered arousal error from 0.936 to 0.885 (difference −0.051, 95% interval [−0.123, +0.022]), a favorable but inconclusive estimate; valence showed no gain, and no model predicted the valence of unseen themes.
- **Level 2** (61 participants, 2,416 later-day ratings): the best physiological model scored 1.571 against 1.573 for previous ratings alone (interval [−0.012, +0.009]); none of five prespecified models passed the decision threshold.

Across both levels, physiology did not add a demonstrable gain over the strongest non-physiological reference.

## Deliverables

| | |
|---|---|
| Paper (5 pages) | [`paper/main.pdf`](paper/main.pdf) · source [`paper/main.tex`](paper/main.tex) |
| Slides | [`presentation/Team11_Presentation.pdf`](presentation/Team11_Presentation.pdf) · editable [`.pptx`](presentation/Team11_Presentation.pptx) · [backup slides](presentation/Team11_Jury_Backup_Slides.pdf) |
| Level 1 report | [`docs/team_integration/level1_report.md`](docs/team_integration/level1_report.md) |
| Level 2 report | [`docs/research/master_scientific_report.md`](docs/research/master_scientific_report.md) |

## How to read this repository

Read it in this order. Each step names the folder, what it contains and where its results are.

| Step | Folder or file | What it does | Results |
|---|---|---|---|
| 0 · Ratings only | [`analysis/ratings.py`](analysis/ratings.py) | Splits rating variance into video, viewer and residual (video: 31.5% of arousal, 74% of valence) and measures the reliability of video means | `paper/figures/fig1*`, `fig2*`, `paper/tables/step0.tex` |
| 1 · Video features | [`analysis/video_features.py`](analysis/video_features.py), [`analysis/sensory_replay.py`](analysis/sensory_replay.py) | Six audiovisual features per clip: luminance, motion and loudness over the first 10.25 s (and 8 s) | private CSVs (derived from the clips) |
| 2 · Physiology | [`analysis/compact_verified.py`](analysis/compact_verified.py), [`scripts/features/`](scripts/features) | EEG band power, respiration and skin conductance per trial, on quality-checked windows | private CSVs (derived from the recordings) |
| 3 · Level 1 | [`analysis/level1.py`](analysis/level1.py), [`analysis/render_level1.py`](analysis/render_level1.py) | Four ridge models (fold mean, S, P, S+P) on held-out themes, theme bootstrap, sensitivity panels | [`docs/team_integration/`](docs/team_integration), `paper/figures/level1_*`, `paper/tables/level1*` |
| 4 · Level 2 | [`scripts/development/`](scripts/development) | Cross-Day Residual Adaptation and the six development phases | [`docs/research/`](docs/research), `paper/figures/phase6_*` |
| 5 · Paper figures | [`analysis/paper_figures.py`](analysis/paper_figures.py) | Study-design diagram and session-retrieval chart | `paper/figures/two_level_framework.pdf`, `session_retrieval_release.pdf` |

Other folders:

| Folder or file | Role |
|---|---|
| [`scripts/eda/`](scripts/eda) | Dataset audit: annotations, timing, cohorts, release-level statistics |
| [`scripts/validation/`](scripts/validation) | Checks that no participant is in both training and test splits |
| [`analysis/panel.py`](analysis/panel.py), [`analysis/individual.py`](analysis/individual.py), [`analysis/louis_process.py`](analysis/louis_process.py) | First versions of Levels 1 and 2 and of the per-trial extractor, kept for traceability; superseded by `level1.py` and the Level 2 study |
| [`analysis/common.py`](analysis/common.py) | Shared paths, loading and plotting helpers |
| [`process.py`](process.py) | Entry point for the organizer's runner: a quality check of pre-video rest windows (no model) |
| [`DATASET.md`](DATASET.md), [`docs/`](docs), [`starting_notebooks/`](starting_notebooks), [`sample/`](sample) | Material provided by the organizers |

## What can be rerun from this repository

| Runnable with public material | Needs the authorized dataset |
|---|---|
| Step 0 (`analysis/ratings.py`) with the release's `labels_train.csv` | Video and physiological features (Steps 1–2) |
| The 66 unit tests (synthetic data) | Level 1 and Level 2 model fits (Steps 3–4) |
| `habs run --data ./sample --out ./out` (rest quality check) | Step 5 diagram data (session probe aggregate) |
| Paper tables and figures from the saved `docs/team_integration/level1_results.json` | |

The dataset terms keep recordings, clips, row-level ratings and derived per-trial tables out of public storage, so the model fits ran on a separate machine and only aggregate results are committed here. Each folder in `docs/` lists the exact commands, and [`docs/team_integration/reproduce.md`](docs/team_integration/reproduce.md) gives the full chain.

## Setup and tests

```bash
python -m pip install -r requirements.txt -r analysis/requirements.txt
python -m unittest discover -s scripts/eda -p 'test_*.py'
python -m unittest discover -s scripts/features -p 'test_*.py'
python -m unittest discover -s scripts/validation -p 'test_*.py'
python -m unittest discover -s scripts/development -p 'test_*.py'
```

Organizer runner on the public sample:

```bash
python -m pip install 'habs-hack @ git+https://github.com/HABS-BRAIN/habs-hack@main'
habs run --data ./sample --out ./out
```

Python 3.12. The submission workflow reads the team credential from the repository secret `HABS_KEY`.
