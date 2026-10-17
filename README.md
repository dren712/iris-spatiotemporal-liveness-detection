# Lightweight Spatio-Temporal Deep Learning Framework for Iris Liveness Detection Against Video Replay Attacks

A PyTorch research implementation of video-level iris presentation attack detection using a shared MobileNetV3-Small encoder and an LSTM. The completed study used validation-only checkpoint selection and one locked held-out test evaluation. This repository contains the implementation, tests, aggregate evidence and manuscript source. **The biometric dataset, individual recording records and trained weights are private and are not distributed.**

## Motivation and architecture

A best-frame approach summarizes a video spatially. This project instead preserves multiple ordered observations for temporal classification, while keeping the encoder compact. The incremental benefit of the LSTM has **not** been isolated with a CNN-only ablation.

```text
Input video
  → uniform sampling of 16 temporally ordered RGB frames
  → whole-frame resize to 224×224
  → ImageNet normalization
  → shared pretrained MobileNetV3-Small
  → 576-dimensional vector per frame
  → 16×576 feature sequence
  → one-layer unidirectional LSTM, hidden size 256
  → dropout 0.3
  → Linear(256, 2)
  → Bona Fide (Real=0) / Replay (1)
```

Input: `[B,16,3,224,224]`; output: `[B,2]` logits. Dropout applies during training only. CrossEntropyLoss consumes logits; inference uses argmax (ties choose Real). Sampling uses integer-cast uniform frame indices, including endpoints; it is not timestamp-uniform sampling. The final pipeline uses whole frames, with no iris segmentation/ROI extraction, pseudo-depth, quality-feature fusion, attention or transformer.

## Repository structure

```text
configs/                 Dataset/model and two-stage training configuration
src/                     Video pipeline, model, training and metric functions
scripts/                 Inventory, splitting, training, testing and timing entry points
tests/                   Synthetic unit/integration tests; one private-audit test
data/README.md          Restricted-data notice (no dataset files)
docs/                    Protocol, provenance and release/reference audits
paper/                   Public IEEEtran manuscript source
outputs/tables/          Selected aggregate CSV/Markdown/LaTeX tables
outputs/plots/           Six aggregate charts, no sample images
outputs/results_summary.json
requirements.txt         Original supported dependency ranges
requirements-tested.txt  Versions observed in the tested research environment
LICENSE                  All rights reserved; no general reuse license
```

## Installation and environment

Use Python 3.11; the recorded environment was Python 3.11.16 on macOS 26.5 arm64. From a clone:

```sh
git clone https://github.com/escapist0411/iris-spatiotemporal-liveness-detection.git
cd iris-spatiotemporal-liveness-detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The original dependency ranges are retained. `requirements-tested.txt` records installed versions actually observed during release checks: NumPy 2.4.6, OpenCV-headless 4.14.0.94, PyTorch 2.14.1, torchvision 0.29.1, PyYAML 6.0.3, Pillow 12.3.0, pytest 9.1.1 and matplotlib 3.11.2. It is an environment record, not a guarantee of wheel availability on every platform. For a compatible environment with these wheels, install using `python -m pip install -r requirements-tested.txt`. Fresh dependency installation was not repeated during release preparation; validation used the existing environment. Initial ImageNet pretraining requires an official torchvision weight download or an existing local cache.

CPU and native Apple MPS are supported by the recorded training entry point. Training chooses MPS only when available and the local stability probe succeeds; otherwise it uses CPU. Implicit MPS fallback is forbidden. Seeds are set to 42, but bitwise equivalence across hardware/software is not guaranteed. No CUDA training claim is made.

## Private data and authorized local preparation

See [data/README.md](data/README.md). Authorized users must provide data locally; this repository offers no dataset download or access grant. Expected directories:

```text
data/raw/real/
data/raw/fake/
```

In a **fresh clone used for a new authorized run**, create the folders and supply your authorized original files. Then run:

```sh
mkdir -p data/raw/real data/raw/fake
python scripts/inspect_dataset.py
python scripts/create_splits.py
python scripts/test_dataloader.py
```

The last command creates local private frame montages; they remain ignored. Inventory, split manifests and output paths are generated locally and never belong in a public commit. Inspect failures before proceeding. Do not run split-generation commands over the preserved completed study. Its original split and locked results remain unchanged outside this public release.

The recorded collection has 234 readable videos (117 Real/117 Replay), zero detected unreadable videos, and six exact duplicate copies excluded only from manifests. The unique set has 228 videos (112/116). Train/validation/test sizes are 160/34/34, with class counts 78/82,17/17,17/17. Recording-prefix groups linked through duplicate aliases were kept together. Subject independence is **UNKNOWN**. The existing training checks require these recorded partition sizes; using another dataset requires a separately documented study configuration/protocol. Private split membership is withheld, so exact public reproduction of the reported accuracy is not possible from this repository alone.

## Training and selected-model evaluation

The following are the real entry points for a **fresh authorized run after preparation**. They are not commands to repeat or overwrite the completed study:

```sh
PYTHONHASHSEED=42 python scripts/probe_training_device.py
PYTHONHASHSEED=42 python scripts/train_phase4.py train
PYTHONHASHSEED=42 python scripts/train_phase4.py test
```

A freezes the CNN and BatchNorm statistics, training the LSTM/head with AdamW LR 0.001, weight decay 0.0001, batch 4, at most 15 epochs and patience 5. B starts from A's best checkpoint and fine-tunes features 11–12 with backbone/head rates 0.00001/0.0001 for at most 10 epochs. Both use CrossEntropyLoss, sequence-consistent ±5° rotation and brightness/contrast factors 0.9–1.1 during training only. There is no class weighting, scheduler or optional hyperparameter sweep.

Within each stage, minimum validation loss selects the checkpoint. Between A/B, lower validation ACER, higher F1, lower loss, then parameter count determine selection. The final selected study model was **A, epoch 3**, after 8 A epochs; B ran 10 with best epoch 6. The `test` command evaluates the newly selected checkpoint once, then refuses further evaluations using its start marker. `train` refuses after selection lock. Do not remove these guards to tune against test outcomes.

Locally generated outputs include `outputs/checkpoints/final_mobilenetv3_lstm.pt`, `outputs/phase4/selection_lock.json`, and `outputs/test_predictions.csv`; all remain ignored. The public copy's training input snapshot no longer depends on private historical Phase 3 files; the architecture, optimizer, selection and decision rules are preserved. No full training or private test evaluation was repeated for this release.

## Automated tests and benchmark commands

```sh
python -m pytest -q
python -m compileall -q src scripts tests
```

The source study suite passed 61 tests. In a clean public copy, the historical-private-manifest integrity test is skipped explicitly; synthetic pipeline/model/training/metric tests still run without the dataset or pretrained downloads. Additional release tests check fresh-run audit protection. See [release audit](docs/RELEASE_AUDIT.md) for the final release counts.

After completing your own local authorized run, the existing timing script can be invoked sequentially:

```sh
python scripts/benchmark_phase5.py --device cpu
python scripts/benchmark_phase5.py --device mps
```

Only use the MPS command on a supported machine. Timing uses training videos and does not recompute test classification metrics. Local timing output includes private video paths and must stay ignored. New hardware/runs do not replace the recorded results below.

## Recorded experimental results

Real/bona fide is class0; Replay/attack is class1. Confusion matrices use true rows and predicted columns in that order. APCER=FN/(TP+FN), BPCER=FP/(TN+FP), ACER=(APCER+BPCER)/2.

| Metric | Validation (%) | Locked test (%) |
|---|---:|---:|
| Accuracy | 97.06 | 100.00 |
| Precision | 100.00 | 100.00 |
| Recall | 94.12 | 100.00 |
| F1 | 96.97 | 100.00 |
| Specificity | 100.00 | 100.00 |
| APCER | 5.88 | 0.00 |
| BPCER | 0.00 | 0.00 |
| ACER | 2.94 | 0.00 |

Validation matrix:`[[17,0],[1,16]]`. Test matrix:`[[17,0],[0,17]]`. Test n=34, 17 per class; nominal 95% Wilson accuracy interval **89.85%–100.00%**. The independent-binomial assumption may fail for related recordings or repeated subjects. Perfect observed classification does not imply perfect generalization.

The model has **1,781,538 parameters** (854,530 trainable and 927,008 frozen in A). The locked checkpoint is 7,257,355 bytes, approximately 7.26 decimal MB. **No checkpoint is shipped**; see [artifact policy](outputs/README.md).

![Locked test confusion matrix](outputs/plots/final_test_confusion_matrix.png)

## Computational performance

Apple M5 Pro, 24 GiB RAM; float32; CPU threads 4/OpenCV threads 1. Model-only timing used an already resident `[1,16,3,224,224]` tensor, 10 warm-ups and 50 synchronized measured calls/device. End-to-end timing used 6 fixed training videos, 3 per class, 3 repetitions/device; it includes two-pass decoding, frame sampling, preprocessing, transfer, inference and prediction retrieval.

| Device | Model-only mean ms/video | Model-only videos/s | End-to-end mean ms/video |
|---|---:|---:|---:|
| CPU | 452.86 | 2.21 | 839.09 |
| Apple MPS | 4.94 | 202.54 | 401.86 |

Videos/s is not capture FPS. MPS end-to-end throughput is approximately 2.49 videos/s. Acquisition and model load are excluded; the OS file cache was not flushed. Normal background activity and thermal state were uncontrolled. These figures do not establish a real-time deployed camera system. FLOPs were not measured.

## Published context and limitations

The previous Laplacian best-frame/EfficientNetB7/quality-metric method reported 92.50%/91.67% accuracy and 7.39%/7.80% ACER for 40/60-video tests. Its partitions differ from the present 34-video test, and reporting inconsistencies are documented in the [reference audit](docs/REFERENCE_AUDIT.md). This is **not a strict head-to-head comparison**; no controlled improvement percentage is claimed. Received FusionMobileNet+MiDaS code is a different image-based baseline, not this published method, and is not redistributed here.

Limitations include the small test set, unknown subject independence, controlled available collection, potential capture-session/class confounding, exact-hash checks that miss re-encoded copies, whole-frame aspect-ratio distortion, validation instability/late-epoch overfitting, and a single seeded study. Cross-dataset, independently collected unseen replay-device, and CNN-only ablation evaluations were not performed. Confidence scores are not calibrated. Public reproduction is limited by withheld data, manifests and weights. Runtime and statistical conclusions must retain these qualifications.

## Paper, authors and citation

[IEEEtran manuscript source](paper/final_paper_content.tex) · [paper notes](paper/README.md) · [provenance](docs/PROVENANCE.md)

Authors: Vaishali C. Kulloli; Maheshwari S. Biradar; Shreyas Sadavarte; Vedant Atul Shinde; Siddhi Bhogade; Sakshi Shevkari. Affiliations and contact details were not supplied and are not invented.

Use [CITATION.cff](CITATION.cff) for repository attribution. No publication venue or DOI is claimed for this manuscript:

```bibtex
@misc{kulloli_iris_spatiotemporal_2026,
  author = {Kulloli, Vaishali C. and Biradar, Maheshwari S. and Sadavarte, Shreyas and Shinde, Vedant Atul and Bhogade, Siddhi and Shevkari, Sakshi},
  title = {Lightweight Spatio-Temporal Deep Learning Framework for Iris Liveness Detection Against Video Replay Attacks},
  year = {2026},
  howpublished = {Research code and manuscript},
  url = {https://github.com/escapist0411/iris-spatiotemporal-liveness-detection}
}
```

## License

**All rights reserved. No general reuse license has been granted.** Public availability does not make this an open-source licensed project. See [LICENSE](LICENSE); obtain permission for uses beyond applicable law and platform terms. Third-party dependencies retain their own licenses. Private biometric data and trained weights are excluded.
