# Reproducibility and scope

The published-in-branch tables summarize saved experimental outputs. No participant-level fixture, frozen hidden split, training checkpoint or authorization material is needed to read the tables. Exact replay requires the corresponding authorized inputs and frozen manifests. The repositories linked below remain the source of third-party implementations and their license terms.

## Source and evaluation pins

| Evidence | Pin and scope |
|---|---|
| HABS release | Hugging Face revision 3fea05994e17494a4da6b1d50ad7b7e8d4cdb096. [Dataset terms](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) |
| EmoEEG-MC | OpenNeuro ds005540 v1.0.7, metadata revision 83b5b7f28dea9964a5389509548219a27b755cc4. Author source d59aed5f9880a19df2a7db71f91caa034b8573c7. The historical study used authorized DE and PSD derivatives. [Dataset](https://openneuro.org/datasets/ds005540/versions/1.0.7) · [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12229444/) · [author code](https://github.com/ncclab-sustech/EmoEEG-MC) |
| REFED | Dataset revision 0298355c2823946ac5800b2ec12a082bf2dcd01b. Example source 2fc2e2ef6a37773f94cb99e5b28dac9b4635366d and original TSMMF source ed18d44bd825d36a8640e697effcfe87b2b49edc. Historical access and exact protocol gaps prevented a numerical REFED refit. [Dataset](https://huggingface.co/datasets/REFED2025/REFED-dataset) · [REFED example](https://github.com/REFED-dataset/REFED-codes) · [TSMMF](https://github.com/ThreePoundUniverse/TSMMF-ESWA) |
| LaBraM | Author model and code c431221e6cfd23dbfa9950e0180682fb322b0548. The wrappers use the author’s external MIT-licensed implementation and separate weights. [Pinned source and license](https://github.com/935963004/LaBraM/tree/c431221e6cfd23dbfa9950e0180682fb322b0548) · [paper](https://arxiv.org/abs/2405.18765) |

The independent project architectures draw on [EEGNet](https://arxiv.org/abs/1611.08024), [DeepConvNet](https://arxiv.org/abs/1703.05051), [EEG-Conformer](https://github.com/eeyhsong/EEG-Conformer) and TSMMF. They use HABS-specific scalar readouts and evaluation. External code and data remain subject to their own terms.

## CPU checks

```bash
python -m pip install -r scripts/development/requirements.txt
python -m unittest discover -s scripts/eda -p 'test_*.py'
python -m unittest discover -s scripts/features -p 'test_*.py'
python -m unittest discover -s scripts/validation -p 'test_*.py'
python -m unittest discover -s scripts/development -p 'test_*.py'
python scripts/development/crossday_portable.py --data-dir sample --out-dir out/portable --sample
```

`habs run --data ./sample --out ./out` exercises the official local interface. The entrypoint uses the same fixed rest window and QC checks as the portable research script and writes counts without recording identifiers. Hosted compatibility and the end-to-end competition job were outside this local verification.

## Historical dependency chain

| Stage | Source and evidence |
|---|---|
| Phase 1 and descriptive work | `scripts/eda/run.py` audits the local sample. `population.py` and `full_dataset.py` analyze separately authorized annotation and metadata inputs with signal-window checks. `scripts/features/pilot.py` implements bounded waveform checks |
| V1 and Phase 2 | `crossday_design.py` and `crossday_extract.py` establish chronology and an authorized workload. `crossday_full_linear.py` and `crossday_full_neural.py` preserve the matched design; the reserved V1 score remains historical. `habs_architecture_{data,train,score}.py` hold architecture-specific extraction, fitting and scoring |
| Phase 3 | `emoeeg_crosscontext.py`, `emoeeg_selection_bias.py` and `emoeeg_generalization.py` separate exact replay diagnostics, reconstructed protocol and source-only alternatives; `habs_generalization.py` and `habs_rest_covariance.py` preserve shrinkage and covariance controls |
| Phase 4 | `habs_representation_features.py`, `habs_labram.py` and `habs_representation_models.py` use the frozen waveform windows, fit-only scaling, participant groups and separate signal ablations |
| Phase 5 | `habs_phase5_protocol.py` records three outer participant folds with one inner holdout each. `habs_phase5_train.py` records the nine-epoch budget and transfer recipes. `habs_phase5_evaluate.py` scores the saved predictions without training. `habs_phase5_finalize.py` checks the archived replay and rebuilds aggregate figures in a private local workspace |
| Phase 6 | `habs_phase6.py`, `habs_phase6_variance.py` and `habs_phase6_figures.py` preserve the CPU decomposition and matched summaries. The [protocol](phase6_protocol.md) fixes the references, bootstrap family and stopping threshold |

The authorized workspace retains the original frozen manifests, split routing, upstream digest material, historical runtime details and private results. Key provenance measures were reverified during consolidation, including the 31 frozen V1 files, all ten architecture checkpoint digests, the 96 Phase 5 fit checkpoint/prediction pairs and the Phase 6 manifest. This branch carries a checksum index of the aggregate exports and figure files. Historical commits with hardcoded submission material require organizer credential rotation. The workflow now expects a repository secret. Never store its value in Git.
