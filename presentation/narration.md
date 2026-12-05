# Team 11 narration and speaking plan

Rehearse for **10:00** including transitions. The names and timings below are proposed. Each speaker should make the delivery their own. Use the same estimate, comparator and uncertainty interval shown on the slide.

## 1. What does physiology add? · 0:00–0:50 · Louis Agazzi

Suppose you want to know whether a new video will move its audience. You could ask people to rate it, analyse the video itself, or record physiological signals from a small panel. The recordings add cost, so the question is what they add to what we already know. Brightness, motion and sound can drive both physiological responses and ratings. In this study we ask two versions of that question. One is about how a separate audience might rate a new video. The other is about whether recordings help predict a particular person's rating on another day.

## 2. Dataset and signal checks · 0:50–1:50 · Louis Agazzi

The release-wide ratings analysis covers 27,221 rated trials and 252 rated videos. For Level 1, our authorized development corpus supplied 226 task recordings from 108 participant IDs. We verified all 256 catalog video files, of which 252 appeared in the ratings. A clip reaching the catalog does not guarantee a usable recording or enough viewers. We checked onset and end markers, sampling rates and window bounds. The primary physiology summaries use EEG and respiration. Skin conductance appears in a matched sensitivity after quality filtering. Gaze, pupil and unverified ECG did not enter the models. The Level 1 evaluation also excludes the 74 originally reserved IDs. These checks define the scope of the conclusions.

## 3. Two tasks and two held-out units · 1:50–2:45 · Louis Agazzi

At Level 1 the unit is a video. We average raw arousal or valence ratings across viewers and hold out entire video themes. We compare audiovisual features, physiology from a donor panel, both together, and a training-fold mean. Our stricter check uses different viewers to supply physiology and ratings. At Level 2 the unit is an individual later-day trial. We hold out participants, estimate their rating tendency from day one, and compare predictions for matching day-two trials. The prediction targets and the error distributions differ. So we compare models within a panel and keep the two levels separate. Ilyes will explain what the ratings alone tell us.

## 4. Familiar video ratings agree · 2:45–3:55 · Ilyes Sais

In the release-wide model, video intercepts account for about 31.5 percent of arousal variance and 74 percent of valence variance. The split-half reliability of the full centered video means is 0.976 for arousal and 0.995 for valence. Centering uses a viewer's observed history, so this is a retrospective description. The estimates of about seven arousal raters and one to two valence raters for reliability of point eight come from a model of averaging under exchangeable errors. They are planning estimates, not universal targets. Most importantly, agreement about clips already seen does not tell us how well a prediction model will generalize to an unseen theme.

## 5. What the feature blocks capture · 3:55–5:00 · Ilyes Sais

The audiovisual block has six features. It describes grayscale intensity and how it varies, average and peak frame change, and two digital audio-level summaries. The marker-defined median duration was close to the opening ten and a quarter seconds we measured. We could not verify the exact media seek point, so we also tested the first eight seconds. Grayscale intensity is not calibrated luminance and audio amplitude is not perceived loudness. The physiology block uses quality-screened EEG bandpower and respiration. In the compact EEG and skin-conductance check we hold the contributing video support fixed. These measures give a specific sensory benchmark without covering every visual, acoustic or semantic property. Moncef will show how the comparison turned out.

## 6. Level 1 results · 5:00–6:45 · Moncef Azzouz

The main comparison covers 244 videos across 84 themes. We aggregate repeat observations within each viewer and video before averaging viewers. We select the regularization penalty on inner theme folds and evaluate on outer held themes. For arousal, audiovisual features alone reached 0.936 MAE. Combined features reached 0.885, a reduction of 0.051 rating points. The simultaneous 95 percent interval runs from a reduction of 0.123 to an increase of 0.022. The arousal point estimate looks promising, but the interval does not establish an increment. Valence was different. MAE changed very little and every model had negative held-out R squared, even though viewers agreed strongly about familiar clips.

The disjoint-viewer analysis retained 201 clips. Its arousal change was minus 0.036, again with an interval spanning zero. When we used five or ten physiological donors on the same videos, the favorable point estimate disappeared. This was one subset per size, so there is no general dose-response claim. What took longer than expected was making these comparisons use the same video rows while keeping the predictor and rating viewers genuinely separate in the sensitivity. Muhammad will now show our individual cross-day method.

## 7. Cross-Day Residual Adaptation · 6:45–7:40 · Muhammad Qaisar

Our individual method is Cross-Day Residual Adaptation, or CDRA. It adds four pieces. We first estimate what other viewers tend to report for that video or theme. Then we use ten ratings from the previous day to estimate the person's rating tendency, shrinking the estimate toward zero. We add a population physiological prediction of the remaining error, then fit a small regularized personal slope on the centered calibration examples. The next-day ratings are used only for scoring. In the historical reserved evaluation, neural CDRA scored 1.6510 MAE, against 1.6604 for ratings, across 19 people and 742 queries. The paired interval crossed zero. CDRA gave us a clean test of personalization without establishing superiority.

## 8. Architectures and session information · 7:40–8:35 · Muhammad Qaisar

We spent six phases checking whether a stronger physiological model could change that result. We ran ten initial fits across EEGNet, DeepConvNet, EEG-Conformer, a spectral CNN and a TSMMF-inspired adaptation. Later we tested spectral and connectivity features, cached LaBraM representations, attention pooling, partial tuning, LoRA and rest conditioning. Earlier LaBraM layers stayed cached. One diagnostic was revealing. After past-session normalization, same-session retrieval fell from about 48 percent to about 4 percent. The probe detected much less session information, which can reflect either physiology or recording conditions. This gave us a reason to separate a resting session correction from variation evoked by the current trial.

## 9. Two safeguards against overclaiming · 8:35–9:45 · Muhammad Qaisar

Our external benchmark showed why evaluation rules matter. In a separate converged EmoEEG-MC diagnostic, selecting C on the outcomes being scored raised accuracy by 13.14 percentage points for two classes and 7.66 for seven classes. That demonstrates a bias in our diagnostic. We do not know how the original study chose its settings. On HABS, Phase Six held out participants and kept the same 2,416 later-day queries across the models. Ratings scored 1.572667 and rest EEG scored 1.571220. The simultaneous difference interval crossed zero. We had defined a useful gain as more than 0.05 rating points against both references, with simultaneous upper bounds beyond that threshold. None of the five models passed. Further tuning on the same development participants would not provide independent confirmation. Moncef will close with what we would carry into a new study.

## 10. Practical implications · 9:45–10:00 · Moncef Azzouz

Start with audiovisual features for a new clip and prior ratings for a later-day viewer. Test richer controls and separate panels on fresh data before deciding whether physiology is worth the added cost.
