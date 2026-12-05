# Muhammad Qaisar — approximately three minutes

**Proposed slot:** 6:45–9:45, slides 7–9. Confirm the timing and speaker allocation in rehearsal. Begin after Moncef’s Level 1 sensitivity. Hand back to Moncef for the closing slide.

## Complete spoken script and slide cues

### Slide 7 — Cross-Day Residual Adaptation

**Cue:** Point to the two groups of terms, then read the reserved estimate once. Stress that the later-day query ratings were unavailable for fitting.

Our individual method is Cross-Day Residual Adaptation, or CDRA. It adds four pieces. We first estimate what other viewers tend to report for that video or theme. Then we use ten ratings from the previous day to estimate the person's rating tendency, shrinking the estimate toward zero. We add a population physiological prediction of the remaining error, then fit a small regularized personal slope on the centered calibration examples. The next-day ratings are used only for scoring. In the historical reserved evaluation, neural CDRA scored 1.6510 MAE, against 1.6604 for ratings, across 19 people and 742 queries. The paired interval crossed zero. CDRA gave us a clean test of personalization without establishing superiority.

### Slide 8 — Architectures and session information

**Cue:** Start with the paired architecture objectives. Pause on the retrieval chart. Explain the reduction as a probe result.

We spent six phases checking whether a stronger physiological model could change that result. We ran ten initial fits across EEGNet, DeepConvNet, EEG-Conformer, a spectral CNN and a TSMMF-inspired adaptation. Later we tested spectral and connectivity features, cached LaBraM representations, attention pooling, partial tuning, LoRA and rest conditioning. Earlier LaBraM layers stayed cached. One diagnostic was revealing. After past-session normalization, same-session retrieval fell from about 48 percent to about 4 percent. The probe detected much less session information, which can reflect either physiology or recording conditions. This gave us a reason to separate a resting session correction from variation evoked by the current trial.

### Slide 9 — Two safeguards against overclaiming

**Cue:** Explain what target-selected C means before giving the two numbers. Move to the Phase 6 interval and the stopping line.

Our external benchmark showed why evaluation rules matter. In a separate converged EmoEEG-MC diagnostic, selecting C on the outcomes being scored raised accuracy by 13.14 percentage points for two classes and 7.66 for seven classes. That demonstrates a bias in our diagnostic. We do not know how the original study chose its settings. On HABS, Phase Six held out participants and kept the same 2,416 later-day queries across the models. Ratings scored 1.572667 and rest EEG scored 1.571220. The simultaneous difference interval crossed zero. We had defined a useful gain as more than 0.05 rating points against both references, with simultaneous upper bounds beyond that threshold. None of the five models passed. Further tuning on the same development participants would not provide independent confirmation. Moncef will close with what we would carry into a new study.

## Short rehearsal version

- **7:** CDRA adds video expectation, prior-day rating tendency, population physiology and a centered personal slope. Ten earlier-day examples calibrate the slope. The reserved interval crossed zero.
- **8:** Ten early neural fits, then representations and partial LaBraM adaptation. Same-session retrieval fell from 47.73% to 3.93%. State and recording conditions both remain possible explanations.
- **9:** Scored-target C inflated our external diagnostic by 13.14 and 7.66 points. The Phase 6 rest estimate did not clear the 0.05-point gate. Hand back to Moncef.

## Pronunciation and pacing

- **CDRA:** say “C-D-R-A” after the first expansion, Cross-Day Residual Adaptation.
- **LaBraM:** say “lah-bram.” **LoRA:** “low-rah,” then expand as low-rank adaptation if asked.
- **EmoEEG-MC:** “EE-moh E-E-G M-C.” **MAE:** “M-A-E,” mean absolute error. **Ridge:** regularized regression.
- Say “percentage points” for the benchmark and “rating points” for the MAE gate. Allow a short pause after the interval and the final stopping decision.

**Transitions:** “That was the population question. Now let’s ask what changes for an individual on another day.” End with “We stopped on the development panel. Moncef will close with what we would test on genuinely new data.”
