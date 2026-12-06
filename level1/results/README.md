# Level 1 results and documentation

Population-level question: does the physiology of a viewing panel improve the prediction of the mean ratings of a video from an unseen theme, beyond six audiovisual features?

| File | Content |
|---|---|
| [level1_report.md](level1_report.md) | Results: primary comparison, sensitivity panels, coverage and limits |
| [protocol.md](protocol.md) | Analysis rules fixed before fitting: inclusion, folds, models, metrics |
| [reproduce.md](reproduce.md) | Commands to rerun Level 1 and rebuild the paper tables and figures |
| [matched_comparisons.csv](matched_comparisons.csv) | MAE, RMSE, R² and Spearman of the four models on every panel |
| [level1_results.json](level1_results.json) | Same results with bootstrap and simultaneous intervals |
| [coverage_level1.json](coverage_level1.json) | Number of videos, themes, donors and raters per panel |
| [methodology_audit.md](methodology_audit.md) | Check of splits, leakage and inference for both levels |
| [contribution_matrix.md](contribution_matrix.md) | Each contribution with its evidence and code |
| [novelty_and_related_work.md](novelty_and_related_work.md) | Related work and how this study differs |
| [SHA256SUMS](SHA256SUMS) | Checksums of the aggregate files, paper and slides |

| Level | Held-out unit |
|---|---|
| 1 · Population | Video theme; a stricter check also separates physiology donors from rating viewers |
| 2 · Individual | Participant; see [level2/results](../../level2/results/README.md) |
