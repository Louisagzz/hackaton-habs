# Team 11 narration and speaking plan

Rehearse for **10:00** including transitions. The names and timings below are proposed. Each speaker should make the delivery their own. Use the same estimate, comparator and uncertainty interval shown on the slide.

## 1. What does physiology add? · 0:00–0:45 · Louis Agazzi

Suppose you want to know whether a new video will move its audience. You could ask people to rate it, analyse the video itself, or record physiological signals from a small panel. The recordings add cost, so the question is what they add to what we already know. Brightness, motion and sound can drive both physiological responses and ratings. In this study we ask two versions of that question. One is about how a separate audience might rate a new video. The other is about whether recordings help predict a particular person's rating on another day.

## 2. Dataset and signal checks · 0:45–1:40 · Louis Agazzi

The release-wide ratings analysis covers 27,221 rated trials and 252 rated videos. For Level 1, our authorized development corpus supplied 226 task recordings from 108 participant IDs. We verified all 256 catalog video files, of which 252 appeared in the ratings. A clip reaching the catalog does not guarantee a usable recording or enough viewers. We checked onset and end markers, sampling rates and window bounds. The primary physiology summaries use EEG and respiration. Skin conductance appears in a matched sensitivity after quality filtering. Gaze, pupil and unverified ECG did not enter the models. The Level 1 evaluation also excludes the 74 originally reserved IDs. These checks define the scope of the conclusions.

## 3. Two tasks and two held-out units · 1:40–2:30 · Louis Agazzi

At Level 1 the unit is a video. We average raw arousal or valence ratings across viewers and hold out entire video themes. We compare audiovisual features, physiology from a donor panel, both together, and a training-fold mean. Our stricter check uses different viewers to supply physiology and ratings. At Level 2 the unit is an individual later-day trial. We hold out participants, estimate their rating tendency from day one, and compare predictions for matching day-two trials. The prediction targets and the error distributions differ. So we compare models within a panel and keep the two levels separate. Ilyes will explain what the ratings alone tell us.

## 4. Familiar video ratings agree · 2:30–3:35 · Ilyes Sais

In the release-wide model, video intercepts account for about 31.5 percent of arousal variance and 74 percent of valence variance. The split-half reliability of the full centered video means is 0.976 for arousal and 0.995 for valence. Centering uses a viewer's observed history, so this is a retrospective description. The estimates of about seven arousal raters and one to two valence raters for reliability of point eight come from a model of averaging under exchangeable errors. They are planning estimates, not universal targets. Most importantly, agreement about clips already seen does not tell us how well a prediction model will generalize to an unseen theme.

## 5. What the feature blocks capture · 3:35–4:35 · Ilyes Sais

The audiovisual block has six features. It describes grayscale intensity and how it varies, average and peak frame change, and two digital audio-level summaries. The marker-defined median duration was close to the opening ten and a quarter seconds we measured. We could not verify the exact media seek point, so we also tested the first eight seconds. Grayscale intensity is not calibrated luminance and audio amplitude is not perceived loudness. The physiology block uses quality-screened EEG bandpower and respiration. In the compact EEG and skin-conductance check we hold the contributing video support fixed. These measures give a specific sensory benchmark without covering every visual, acoustic or semantic property. Moncef will show how the comparison turned out.

## 6. Level 1 results · 4:35–5:55 · Moncef Azzouz

The main comparison covers 244 videos across 84 themes. We aggregate repeat observations within each viewer and video before averaging viewers. We select the regularization penalty on inner theme folds and evaluate on outer held themes. For arousal, audiovisual features alone reached 0.936 MAE. Combined features reached 0.885, a reduction of 0.051 rating points. The simultaneous 95 percent interval runs from a reduction of 0.123 to an increase of 0.022. The arousal point estimate looks promising, but the interval does not establish an increment. Valence was different. MAE changed very little and every model had negative held-out R squared, even though viewers agreed strongly about familiar clips.

## 7. Level 1 robustness · 5:55–7:00 · Moncef Azzouz

We then asked what happens when the physiological donors and rating viewers are separate. That reduced coverage to 201 videos across 71 themes. The arousal point estimate still favored combined features by 0.036 MAE, but its pointwise interval again crossed zero. The shorter audiovisual window and the matched skin-conductance variants also gave favorable arousal estimates. These are sensitivity analyses with pointwise intervals and do not replace the primary result. On the same 239 videos, limiting physiology to five or ten donors removed the favorable arousal point estimate. Each size used one deterministic donor subset, so this is not a general dose-response curve. Muhammad will now turn to the individual cross-day task.

## 8. Level 2 methods and six phases · 7:00–8:05 · Muhammad Qaisar

The individual study ran in six phases. We first audited timing and established stimulus and ratings references. We then tested EEG architectures, residual shrinkage, and alternative representations. Phase five examined adaptation, resting-state conditioning and temporal alignment. Phase six separated a resting session correction from an evoked trial correction. On the final panel, three outer participant folds with one inner holdout each evaluated 61 participants and 2,416 matched queries. The ratings reference updates a training-fit video and theme expectation using ten previous-day ratings. The physiological models use information available at prediction time. We average errors first within participant so people with more trials do not dominate the result.

## 9. Level 2 stopping decision · 8:05–9:15 · Muhammad Qaisar

Ratings alone scored 1.572667 MAE. Adding rest EEG moved the point estimate to 1.571220. The simultaneous interval for the difference was minus 0.01150 to plus 0.00861, which spans zero. Evoked EEG did not improve the point estimate and pooled ridge selected zero correction in all folds. Earlier rest conditioning improved several neural comparators. That result says the neural design matters, but it does not show added value over the ratings baseline. The dashed line marks our predefined threshold: simultaneous upper bounds had to be below minus 0.05 against both stimulus and ratings. No model passed. This was source-only development evaluation. Independent confirmation is still unavailable, and the six-phase analysis is closed.

## 10. Practical implications · 9:15–10:00 · Muhammad Qaisar

For a population video pretest, start by measuring the audiovisual properties. The panel physiology result for arousal is worth reporting with its uncertainty, while valence showed no dependable gain. For later-day individual predictions with this protocol, prior ratings are the supported reference. A future study could use a new stimulus catalog, richer sensory measurements and prospectively separate donor and rating panels. Repeated ratings of the same video on different days would also help separate rating noise from session effects. Our practical contribution is a way to ask what physiological recordings add after accounting for the information already available.
