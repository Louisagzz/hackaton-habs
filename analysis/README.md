# Question 1 — Does a panel's physiology pre-test the emotional impact of a video?

Team 11, HABS Neuro-AI Hackathon 2026. Use case: ad pre-testing (HABS Insights).

Each rating is modelled as `a_ij = mu + v_j + p_i + eps_ij` with `v_j = s_j + e_j`:
`a_ij` is the arousal or valence given by viewer `i` to video `j`, `mu` the grand mean, `v_j` the video effect
(sensory part `s_j`: luminance, motion, loudness; emotional-content part `e_j`), `p_i` the viewer effect and
`eps_ij` the residual (this viewer, this video, this moment, plus noise).

- **Level 1 (main):** does the mean physiology of a panel predict the mean arousal and valence of videos from
  unseen themes, beyond their sensory properties? Models S, P and S+P, cross-validated by video theme.
- **Level 2:** does the physiology of one trial predict `eps_ij` for unseen viewers?

## Results so far (Step 0, full ratings table: 27,221 trials, 317 viewers, 252 videos, 84 themes)

| | Arousal | Valence |
|---|---|---|
| Video share of variance (REML) | 31.5 % | 74.0 % |
| Viewer share | 10.3 % | 1.6 % |
| Residual share | 58.1 % | 24.3 % |
| Reliability of video means (split-half, Spearman–Brown) | 0.976 | 0.995 |
| Viewers needed for a reliability of 0.8 | 7.4 | 1.3 |

Figures: [paper/figures/fig1_variance_shares.png](../paper/figures/fig1_variance_shares.png),
[paper/figures/fig2_panel_reliability.png](../paper/figures/fig2_panel_reliability.png).
Levels 1 and 2 were run only on 9 local participants to validate the pipeline; the full run needs the GPU.

## Files

| File | Role |
|---|---|
| `process.py` | Per-trial physiological features of every emotion-video recording (runs locally or on the HABS GPU). |
| `job.json` | Configuration of a `process.py` run: shard, number of shards, participants, time budget, videos. |
| `analysis/common.py` | Paths, loading and merging of labels and trials, within-person standardisation, plot style. |
| `analysis/ratings.py` | Step 0: variance decomposition and reliability of video means (ratings only). |
| `analysis/video_features.py` | Step 1: luminance, motion and loudness of each video (first 10.25 s). |
| `analysis/panel.py` | Step 3, Level 1: models S, P, S+P, permutation tests, theme bootstrap, ceiling, pupil control. |
| `analysis/individual.py` | Level 2: prediction of `eps_ij` for unseen viewers. |
| `paper/main.tex` | Paper draft (compile on Overleaf by uploading the `paper/` folder). |

## Setup

```bash
uv venv hackathon-habs.venv --python 3.12
uv pip install --python hackathon-habs.venv/bin/python -r analysis/requirements.txt
uv pip install --python hackathon-habs.venv/bin/python "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"
source hackathon-habs.venv/bin/activate
```

Data never goes into Git (`sample/.gitignore`, `*.bdf`, `*.mp4`, `out/` are ignored). Local data used here:

```bash
hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir sample --include "labels_train.csv"
hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir sample --include "participants_train.csv"
for p in P120 P124 P126 P128 P129 P131 P137 P138; do
  hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir sample --include "PREPROCESSED/$p/*day-1_task-emotion-video*"
done
for v in chaise spa sdf victoire exploitation couverts maladies illusions2 flirthomme lecture pointing decorationfete toilettes naked violence personneheureuse orage; do
  hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir sample --include "videos/$v/${v}_1.mp4"
done
```

The eight participants are the cohort-1 viewers available locally besides the official P001 sample, and the 17
videos (189 MB) are those they saw most often. Downloads are sequential because parallel ones tend to stall. All
257 videos weigh 4.2 GB.

## Reproduce

Step 0 (about 1.5 min; writes `paper/figures/fig1*`, `fig2*`, `paper/tables/step0.tex`, CSVs in `out/analysis/`):

```bash
python analysis/ratings.py
```

Step 1, sensory features of a folder of videos (about 0.5 s per video):

```bash
python analysis/video_features.py sample/videos
```

Step 2, physiological features, local test on the sample (about 1 s per recording):

```bash
habs run --data ./sample --out ./out/local_run
```

Step 3 and Level 2 on the local test (pipeline check only, results not interpretable with 9 viewers):

```bash
python analysis/panel.py out/local_run/trials.csv --videos out/local_run/video_features.csv --perms 200
python analysis/individual.py out/local_run/trials.csv --perms 200
```

## Full run on the HABS GPU

The team key only works from `main`, so the code must be on `main` before a run. There are 596 emotion-video
recordings (152 GB). Each job processes every `n_shards`-th recording starting at `shard`, writes `trials.csv`
after every recording, and stops cleanly after `minutes` (left-over recordings are listed in `log.csv`).
Shard 0 also computes `video_features.csv` if `/data/videos` exists.

1. Set `job.json`, for example `{"shard": 0, "n_shards": 3, "participants": [], "minutes": 50, "videos": true}`,
   commit and push it to `main`.
2. Run the workflow: Actions → HABS → Run workflow (or `gh workflow run HABS --ref main`).
3. When it ends, repeat with `"shard": 1`, then `"shard": 2`. To rerun only some recordings, list their
   participant IDs in `participants` with `"n_shards": 1`.
4. Download each job's output:

```bash
export HABS_SAS='<results link>'
habs status
habs get <job-id> --out out/gpu/<job-id>
```

5. Analyse all shards together and write the Level 1 figure into the paper:

```bash
python analysis/panel.py out/gpu/*/trials.csv --videos out/gpu/<job-id-of-shard-0>/video_features.csv --paper
python analysis/individual.py out/gpu/*/trials.csv
```

If `/data/videos` does not exist, download the 257 videos (4.2 GB) with
`hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir data --include "videos/*"` and run
`python analysis/video_features.py data/videos`.

## Analysis rules

All windows, features, penalty grids and folds are fixed in the code before the full run. Level 1 keeps the three
videos of a theme in the same fold, and Level 2 keeps all trials of a viewer in the same fold; the ridge penalty is
chosen inside each training fold only. Ratings and features are standardised within each viewer before averaging.
