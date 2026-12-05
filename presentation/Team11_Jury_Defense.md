# Team 11 jury defense

Each answer starts with a spoken response. The second sentence or paragraph supplies technical detail if the jury asks.

### What is genuinely new?

“We set up two matched tests of what physiology adds to information already available, and built CDRA to separate those contributions for the individual.” The architecture families and ridge regression have precedents. The contribution includes the design, controlled implementation and measured limits. The [contribution matrix](Original_Contribution_Summary.md) tracks each claim.

### Why use ridge for Level 1?

“We had 244 video units, correlated features and a clear baseline question. Ridge gives the same manageable model family to all feature blocks.” The penalty, imputation and scaling were fit within grouped inner folds while whole themes stayed outside training. A more complex architecture would change the comparison without increasing the number of independent clips.

### Why did larger networks fail to show improvement?

“Some helped against task-only neural baselines. That advantage did not reliably survive comparison with stimulus and previous ratings.” Rest conditioning reduced errors for certain neural controls. The conservative explanations include weak residual signal, recording and session variability, measurement noise and limited generalization. The experiment does not identify a unique cause.

### What does CDRA contribute?

“It separates knowing the video, knowing the viewer’s rating tendency, population physiology and a small physiological personalization term.” The last term is a centered ridge slope fit on ten earlier-day trials, with no intercept. The reserved −0.0094 MAE interval [−0.0490,+0.0340] covers no improvement.

### How did you prevent leakage?

“We locked the held themes or held participants before fitting. Ratings from held queries were only used to score.” In Level 1 the ridge penalty and transforms are fit in inner theme groups, all four arms share video rows, and viewer repeats are averaged before panel means. CDRA uses leave-person-out stimulus residual targets within fitting data and prior-day calibration. Phase 6 uses a single inner holdout per outer fold. Shared viewers across themes remain an uncertainty limitation.

### Why exclude pupil and ECG?

“We could not establish independent gaze/pupil timing or validate ECG beat detection.” ECG yielded plausible intervals in a bounded spot check, but no independently annotated beat reference was available. Plausibility cannot replace alignment or waveform validation. GSR sensitivities retained explicit calibration, saturation and other quality gates.

### Why does valence have high reliability but poor unseen-theme prediction?

“Agreement among viewers who saw the same clips tells us the means are stable. It does not tell us whether our features predict new clips.” Full-panel valence reliability was 0.995 after retrospective centering; all primary valence models had negative held-out R². These figures measure different quantities.

### Why is the arousal improvement inconclusive?

“Combined MAE was lower by 0.051 points. The simultaneous interval ranged from a 0.123-point reduction to a 0.022-point increase.” The disjoint-viewer analysis also favored combined features on average, with a pointwise interval crossing zero. Five- and ten-donor subsets did not reproduce the favorable point estimate. Each size used one deterministic donor subset.

### What does session-information suppression show?

“The probe became less able to retrieve the recording session, from 47.73% to 3.93%.” This is evidence about that probe on its panel. It does not distinguish fewer recording artifacts from suppressed physiological state information, and it does not demonstrate full invariance or better prediction.

### Can you establish causality?

“No. The contrasts tell us about predictions with and without feature blocks on these data.” Six sensory summaries omit many properties, and viewer composition, choice of videos, and selective signal quality can all matter.

### Did the original benchmark use biased evaluation?

“We cannot tell. We quantified what happens when our reconstruction deliberately chooses settings on the outcomes it scores.” The +13.14 and +7.66 percentage-point results are from the separate converged 12-ID diagnostic. The full 54-ID grid has some convergence and solver caveats. The original paper’s exact choices were not recovered.

### Why stop?

“Our gate required credible improvement of at least 0.05 rating points against both stimulus and ratings. None of five candidates passed.” This was a study-defined margin. Once the planned tests were complete, additional optimization on the same people would not supply independent evidence.

### Can HABS deploy this as a commercial system?

“The study supports starting with the simpler audiovisual or ratings reference under the evaluated conditions. It does not validate deployment.” A deployment case would need prospective benefit, calibration and representative measurement. We did not compare physiology directly against querying the same donor panel for self-reports.

### What follow-up would be convincing?

“Lock the question before seeing fresh data, use a new clip catalog and separate donors from rating viewers.” Measure richer sensory features, playback offsets, synchronized modalities, and repeated same-person/same-video ratings on separate days. Prospectively define cost and a meaningful error margin, test panel-size stability over repeated draws, and include a direct donor-rating comparator.

### How can the research be reproduced?

“The package reproduces the reported tables and figures from frozen aggregates. Full analysis uses the pinned data release and role definitions under authorized access.” The repository separates the Level 1 and cross-day implementation and links the aggregate artifacts and commands. The SHA-256 manifest checks submitted bytes.

### Why does the organizer runner do bounded rest QC?

“The organizer sample exercises the entrypoint and one rest-session quality check. The research workflows use separate commands and inputs.” No hosted prediction run was verified. The reviewed research guidelines specify a documented repository, recorded presentation, and written summary. If a separate hosted demonstration is required, the team needs organizer confirmation of its expected scope.
