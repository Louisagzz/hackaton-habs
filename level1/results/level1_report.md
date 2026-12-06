# Team 11 integration results

The Level 1 comparison used **244 videos across 84 themes**. Adding panel physiology did not establish a change in MAE for arousal and did not establish a change in MAE for valence.

| Rating | Audiovisual MAE | Combined MAE | ΔMAE, simultaneous 95% | ΔR², simultaneous 95% |
|---|---:|---:|---|---|
| Arousal | 0.936 | 0.885 | -0.051 [-0.123, +0.022] | +0.068 [-0.057, +0.193] |
| Valence | 2.027 | 2.022 | -0.005 [-0.173, +0.162] | -0.067 [-0.238, +0.103] |

## Sensitivity checks

| Panel | Videos / themes | Arousal ΔMAE [95%] | Valence ΔMAE [95%] |
|---|---:|---|---|
| Disjoint viewers | 201 / 71 | -0.036 [-0.113, +0.038] | -0.014 [-0.126, +0.102] |
| Opening 10.25 s, matched | 244 / 84 | -0.051 [-0.111, +0.007] | -0.005 [-0.141, +0.135] |
| Opening 8 s, matched | 244 / 84 | -0.061 [-0.122, -0.002] | -0.031 [-0.162, +0.109] |
| Cached EEG + GSR | 244 / 84 | -0.057 [-0.112, -0.003] | +0.067 [-0.039, +0.179] |
| Louis compact EEG + GSR | 244 / 84 | -0.057 [-0.106, -0.009] | +0.035 [-0.053, +0.124] |
| Five donors, fixed videos | 239 / 82 | +0.045 [-0.012, +0.105] | +0.154 [+0.065, +0.246] |
| Ten donors, fixed videos | 239 / 82 | +0.001 [-0.067, +0.068] | +0.124 [+0.026, +0.220] |

Negative MAE differences favor physiology. Sensitivity intervals are pointwise and resample themes.

The arousal point estimate favored combined features with both opening windows and both matched GSR representations. The 8-second and GSR intervals narrowly excluded zero before adjustment, and the predefined primary simultaneous bounds crossed zero. The disjoint-viewer arousal estimate was −0.036 [−0.113, +0.038]. On the same 239 videos, subsampling to five or ten donors removed the favorable arousal point estimate. It also increased valence error in both sensitivity runs. These are one deterministic donor subset per size, so they cannot establish a general dose-response curve. All four valence models had negative held-out R² on the primary panel despite strong release-wide agreement on familiar videos.

## Coverage and provenance

- All 256 pinned assets passed SHA-256 verification. The primary file window had six finite measurements for 256 assets.
- The primary panel had median 42 donors and 38 rating viewers per video. The disjoint check used separate participant IDs from the frozen fit and validation sets.
- The compact replay retained 11,001 windows of 11,352 events across 226 developmental recordings. All 74 originally reserved IDs were excluded from predictive analysis.
- The teammate ratings-only table reproduced byte for byte. It reported 31.5% and 74.0% video variance, reliability 0.976 and 0.995, and 7.4 and 1.3 centered-panel viewers at reliability 0.8. The cohort-adjusted analysis estimated 31.58% and 74.15%.
- An ECG spot check produced plausible intervals in 36 short windows, without independent heartbeat annotations. No ECG features entered the models. Gaze and pupil were excluded for unresolved timing.
- The marker-defined median duration was 10.254 s. Media seek offsets were not verified, so results include an 8 s opening-window sensitivity. Audio variables are digital RMS levels and brightness variables are uncalibrated grayscale summaries.
- Physiology may add information not captured by these six sensory features. Unmeasured sensory properties, content and composition of the viewer cohorts remain candidates for explanation.

## Level 2 remains frozen

On 61 participant IDs and 2,416 later-day queries, ten previous-day ratings scored 1.572667 MAE and rest EEG scored 1.571220. The simultaneous difference interval was [−0.01150, +0.00861]. No model met the Phase 6 stopping rule. Louis’s individual prototype and this cross-day protocol have different estimands.

[Four-arm results](matched_comparisons.csv) · [Uncertainty and sensitivity](level1_results.json) · [Coverage](coverage_level1.json) · [Paper](../../paper/main.pdf)
