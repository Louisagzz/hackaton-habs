# Team 11 integration

This branch combines Louis's population-level sensory analysis with the completed cross-day individual prediction study. The [combined paper](../../paper/main.pdf) and [aggregate Level 1 report](level1_report.md) present the matched four-arm evaluation. See the [analysis rules](protocol.md) and [reproducibility instructions](reproduce.md). The [contribution matrix](contribution_matrix.md), [methodology audit](methodology_audit.md), and [related work](novelty_and_related_work.md) document the release. The [presentation files](paper_and_presentation.md) and [final checklist](Submission_Checklist.md) are ready for team review.

| Research level | Question | Held-out unit |
|---|---|---|
| Level 1 | Does physiology from a pretest panel improve predictions of the mean ratings of an unseen video beyond its measured audiovisual properties? | Video theme. The disjoint-viewer analysis also separates physiology donors from rating targets |
| Level 2 | Does physiology improve later-session individual arousal predictions after accounting for stimulus and previous ratings? | Participant. The Phase 6 stopping rule and its results are preserved |

The same two parent feature branches remain intact. Historical sensory, physiology and individual analysis code is retained with attribution. This branch uses a separate Level 1 evaluation module and leaves the organizer-facing rest QC entrypoint in place. The archive contains only approved aggregate evidence, implementation source and study documentation. Source media, participant-level artifacts and private input manifests remain local.
