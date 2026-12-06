# What Does Physiology Add?

**HABS Neuro-AI Hackathon 2026 · Team 11** — Louis Agazzi, Muhammad Qaisar, Ilyes Sais, Moncef Azzouz

HABS records the brain and body of a small panel watching a video. Recording is expensive, so it is only worth it if it reveals something that cheaper information does not. Two pieces of cheap information are always available: the video file itself, from which brightness, motion and loudness can be computed for free, and what people say when asked. We test whether physiology beats them.

## The two questions

**Level 1 · Population pretest.** For a new video, does the *average* physiology of a viewing panel predict the video's mean arousal and valence better than six audiovisual features of the file? This matters because the body reacts to loud sounds and bright frames even without emotion: if physiology only reflects sensory input, analysing the file would do as well. Models are tested on whole video themes they have never seen.

**Level 2 · Individual prediction.** For one person, does their physiology predict the arousal rating they give on a later day better than the video and ten of their earlier ratings? Knowing someone's rating habits already helps; physiology must capture something those habits do not. Models are tested on participants they have never seen.

| | Level 1 · Population | Level 2 · Individual |
|---|---|---|
| Target | Mean rating of a video | One viewer's rating on day 2 |
| Cheap reference | Six audiovisual features of the file | Video expectation + the viewer's day-1 ratings |
| Physiology added | Panel-average EEG and respiration | The viewer's EEG, respiration, skin conductance |
| Held out | Whole video themes | Whole participants |

## Results

- **Level 1** (244 videos, 84 themes): adding panel physiology lowered the arousal error from 0.936 to 0.885 rating points (difference −0.051, 95% interval [−0.123, +0.022]), a favourable but inconclusive trend. No model predicted the valence of unseen themes.
- **Level 2** (61 participants, 2,416 later-day ratings): after six increasingly complex development phases, the best physiological model scored 1.571 against 1.573 for previous ratings alone (interval [−0.012, +0.009]); none passed the predefined threshold.

Ratings themselves are cheap and reliable: about eight viewers give a reliability of 0.8 for arousal. Physiology did not demonstrably replace or improve on asking people; its value has to be shown on what ratings do not capture.

## Deliverables

| | |
|---|---|
| Paper | [`paper/main_v2.pdf`](paper/main_v2.pdf) (explanatory version) · [`paper/main.pdf`](paper/main.pdf) (compact version) |
| Slides | [`presentation/Team11_Presentation.pdf`](presentation/Team11_Presentation.pdf) · editable [`.pptx`](presentation/Team11_Presentation.pptx) · [backup slides](presentation/Team11_Jury_Backup_Slides.pdf) |
| Level 1 results | [`level1/results/level1_report.md`](level1/results/level1_report.md) |
| Level 2 results | [`level2/results/master_scientific_report.md`](level2/results/master_scientific_report.md) |

## How to read this repository

```
level1/            Population pretest: code in pipeline order, results in level1/results/
level2/            Individual prediction: code of the six phases, results in level2/results/
shared/            Code used by both levels: dataset audit, signal windows, split checks, paper figures
paper/             The paper (LaTeX source, PDF, figures, tables)
presentation/      The slides
process.py         Entry point called by the organizers' runner (rest-window quality check)
docs/, DATASET.md, starting_notebooks/, sample/   Material provided by the organizers
```

### Level 1 pipeline (`level1/`)

| Step | File | What it does | Output |
|---|---|---|---|
| 0 | [`ratings_structure.py`](level1/ratings_structure.py) | Splits rating variance into video, viewer and residual (video: 31.5% of arousal, 74% of valence); reliability of video means and panel size needed | `paper/figures/fig1*`, `fig2*`, `paper/tables/step0.tex` |
| 1 | [`download_videos.py`](level1/download_videos.py) | Downloads and checksums the 256 clips | private media folder |
| 2 | [`video_features.py`](level1/video_features.py), [`video_features_replay.py`](level1/video_features_replay.py) | Six audiovisual features per clip over the first 10.25 s (and 8 s) | private CSVs |
| 3 | [`trial_physiology.py`](level1/trial_physiology.py), [`panel_physiology.py`](level1/panel_physiology.py) | EEG band power, respiration and skin conductance per trial on quality-checked windows | private CSVs |
| 4 | [`evaluate_models.py`](level1/evaluate_models.py) | Four ridge models (fold mean, S, P, S+P) on held-out themes, theme bootstrap, sensitivity panels | [`level1/results/`](level1/results) |
| 5 | [`make_paper_tables.py`](level1/make_paper_tables.py), [`write_report.py`](level1/write_report.py) | Paper tables and figures, and the written report, from the saved results | `paper/tables/level1*`, `paper/figures/level1_*`, `level1_report.md` |

[`common.py`](level1/common.py) holds shared paths and helpers. [`prototype_panel.py`](level1/prototype_panel.py) and [`prototype_individual.py`](level1/prototype_individual.py) are the first versions of the two levels, kept for traceability. The step-by-step commands are in [`level1/results/reproduce.md`](level1/results/reproduce.md).

### Level 2 pipeline (`level2/`)

Six phases, each a more complex attempt to beat the rating reference: references and data audit, Cross-Day Residual Adaptation and five EEG encoders, shrinkage and an external benchmark, EEG representations including a foundation model, partial fine-tuning with resting EEG, and a final rest-versus-evoked decomposition with a stopping rule. [`level2/README.md`](level2/README.md) maps each phase to its scripts; results are in [`level2/results/`](level2/results).

### Shared code (`shared/`)

| Folder | Role |
|---|---|
| [`shared/eda/`](shared/eda) | Dataset audit: annotations, timing, cohorts, release-level statistics |
| [`shared/features/`](shared/features) | Signal windows, quality checks and simple baselines, used by both levels |
| [`shared/validation/`](shared/validation) | Checks that no participant is in both training and test splits |
| [`shared/paper_figures.py`](shared/paper_figures.py) | Study-design diagram and session-retrieval chart of the paper |

## What can be rerun from this repository

| Runnable with public material | Needs the authorized dataset |
|---|---|
| Level 1 step 0 with the release's `labels_train.csv` | Video and physiological features (Level 1 steps 1–3) |
| Paper tables and figures from `level1/results/level1_results.json` (step 5) | Level 1 and Level 2 model fits |
| The 66 unit tests (synthetic data) | |
| `habs run --data ./sample --out ./out` | |

The dataset terms keep recordings, clips, row-level ratings and derived per-trial tables out of public storage, so the model fits ran on a separate machine and only aggregate results are committed.

## Setup and tests

Python 3.12.

```bash
python -m pip install -r requirements.txt -r level1/requirements.txt
python -m unittest discover -s shared/eda -p 'test_*.py'
python -m unittest discover -s shared/features -p 'test_*.py'
python -m unittest discover -s shared/validation -p 'test_*.py'
python -m unittest discover -s level2 -p 'test_*.py'
python level1/make_paper_tables.py level1/results/level1_results.json out/render
```

Organizer runner on the public sample:

```bash
python -m pip install 'habs-hack @ git+https://github.com/HABS-BRAIN/habs-hack@main'
habs run --data ./sample --out ./out
```

The submission workflow reads the team credential from the repository secret `HABS_KEY`.
