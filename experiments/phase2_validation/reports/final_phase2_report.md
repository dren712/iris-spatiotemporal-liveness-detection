# Phase2 experimental validation — final report

CASE C: temporal mean pooling outperformed LSTM on the aggregate of three prespecified seeds. Mean pooling achieved 98.46% ± 0.00% accuracy and LSTM 96.41% ± 3.55%. No measurable aggregate benefit from LSTM was observed under this protocol.

## Dataset and protocol

| Split | Real | Replay | Total | Connected groups |
| --- | --- | --- | --- | --- |
| train | 57 | 62 | 119 | 3 |
| val | 22 | 22 | 44 | 3 |
| test | 33 | 32 | 65 | 2 |

234 raw readable videos; 228 unique; 6 exact copies excluded from manifests; 0 unreadable. Exact/prefix isolation passes; strict near-duplicate screen found 0 candidates. Replay-date groups are disjoint; bona fide date is shared. Subject-level independence could not be verified.

## Main comparison

| Model | Temporal strategy | Parameters | Accuracy % | F1 % | APCER % | BPCER % | ACER % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3 + Mean Pooling | Mean of 16 frame features | 928,162 | 98.46 ± 0.00 | 98.41 ± 0.00 | 3.12 ± 0.00 | 0.00 ± 0.00 | 1.56 ± 0.00 |
| MobileNetV3 + LSTM | LSTM 256 | 1,781,538 | 96.41 ± 3.55 | 96.12 ± 3.98 | 7.29 ± 7.22 | 0.00 ± 0.00 | 3.65 ± 3.61 |

| Metric | B−A mean ± paired-seed SD (percentage points) | Seed42 /123 /2026 differences |
| --- | --- | --- |
| accuracy | -2.05 ± 3.55 | +0.00 / -6.15 / +0.00 |
| f1 | -2.30 ± 3.98 | +0.00 / -6.89 / +0.00 |
| apcer | 4.17 ± 7.22 | +0.00 / +12.50 / +0.00 |
| bpcer | 0.00 ± 0.00 | +0.00 / +0.00 / +0.00 |
| acer | 2.08 ± 3.61 | +0.00 / +6.25 / +0.00 |

## Seed-level evidence

| Model | Seed | Best epoch/ran | Accuracy % | Precision % | Recall % | F1 % | Specificity % | APCER % | BPCER % | ACER % | Wilson95% accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_mean | 42 | 15/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| B_lstm | 42 | 6/11 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| A_mean | 123 | 15/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| B_lstm | 123 | 3/8 | 92.31 | 100.00 | 84.38 | 91.53 | 100.00 | 15.62 | 0.00 | 7.81 | 83.22–96.67% |
| A_mean | 2026 | 15/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| B_lstm | 2026 | 11/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |

| Model | Seed | Matrix [[TN,FP],[FN,TP]] |
| --- | --- | --- |
| A_mean | 42 | [[33, 0], [1, 31]] |
| B_lstm | 42 | [[33, 0], [1, 31]] |
| A_mean | 123 | [[33, 0], [1, 31]] |
| B_lstm | 123 | [[33, 0], [5, 27]] |
| A_mean | 2026 | [[33, 0], [1, 31]] |
| B_lstm | 2026 | [[33, 0], [1, 31]] |

## Complexity and performance

| Model | Seed | Total params | Trainable params | Checkpoint bytes | Decimal MB |
| --- | --- | --- | --- | --- | --- |
| A_mean | 42 | 928162 | 1154 | 3840339 | 3.840339 |
| B_lstm | 42 | 1781538 | 854530 | 7255087 | 7.255087 |
| A_mean | 123 | 928162 | 1154 | 3840587 | 3.840587 |
| B_lstm | 123 | 1781538 | 854530 | 7255339 | 7.255339 |
| A_mean | 2026 | 928162 | 1154 | 3840835 | 3.840835 |
| B_lstm | 2026 | 1781538 | 854530 | 7255591 | 7.255591 |

| Model | Device | Forward mean ms | Median ms | SD ms | Min ms | Max ms | Videos/s | E2E mean ms | E2E videos/s | Decode/preprocess ms | E2E inference ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_mean | cpu | 627.749 | 627.469 | 6.088 | 614.135 | 660.048 | 1.593 | 1274.534 | 0.785 | 617.951 | 656.399 |
| B_lstm | cpu | 630.544 | 631.040 | 46.172 | 526.080 | 736.760 | 1.586 | 1369.743 | 0.730 | 718.062 | 651.652 |
| A_mean | mps | 10.329 | 10.080 | 4.387 | 5.018 | 18.619 | 96.813 | 736.315 | 1.358 | 709.641 | 24.554 |
| B_lstm | mps | 5.464 | 5.391 | 0.333 | 4.975 | 6.215 | 183.030 | 783.036 | 1.277 | 757.932 | 22.894 |

## Interpretation and decision gate

LSTM matched mean pooling in seeds 42 and 2026 but made four additional replay false negatives in seed 123. Its mean accuracy was lower by 2.05 percentage points, F1 lower by 2.30 points, and ACER higher by 2.08 points. This is descriptive evidence on one fixed split, not statistically established superiority of mean pooling. The frozen encoder already supplies highly discriminative spatial features in this collection; this is a plausible explanation, not a demonstrated causal mechanism. The extra recurrent head capacity did not yield better observed decisions. The near-perfect mean-pooling results also retain the CASE D concern about evaluation difficulty and generalization.

Recommend the simpler mean-pooling model as the leading deployment candidate for discussion, while retaining the LSTM as the evaluated temporal comparator. Do not change the proposed architecture or rewrite the paper without approval. First prioritize a prospectively collected, subject/session/device-disjoint or cross-domain evaluation with multiple independent held-out groups. An independently specified future temporal-order ablation could test whether ordering contributes beyond head capacity. For Phase 3 IEEE preparation, report all three seeds, both architectures, PAD error rates and nominal Wilson intervals; remove any claim that LSTM improved detection in this controlled study, and explain the retrospective and acquisition-confounding limitations. No result was selected to approach a target accuracy.

## External comparisons and Experiment C

Published baseline used for contextual comparison only; no local reproduction was claimed. See `external_literature.md` and `../metrics/external_literature.csv` for five distinct external settings. No external model was trained and no mixed-dataset accuracy ranking was created.

## Limitations

Only 8 connected groups and 2 test groups; unknown subjects/devices; single bona fide acquisition date; potential session/class/background/display confounding; near-duplicate screen is not exhaustive; whole-frame aspect distortion; one fixed retrospective split; 65 videos are not 65 independent sessions. Some new test examples were used in old development. No old checkpoint was reused, but this is not external confirmation. Three training seeds characterize optimization variability only. The aggregation ablation also changes head capacity, so it does not isolate temporal ordering from parameter count. Shared hyperparameters provide controlled conditions but are not proven optimal for either model. Wilson intervals assume independent Bernoulli trials and are nominal here. No formal statistical significance or equivalence claim is made. No target accuracy was used in splitting, training or reporting.

## Verification and preserved work

Existing suite initially 61 passed. Final combined suite 70 passed, including new shape,mean-invariance,metric orientation,deterministic group/duplicate isolation,near-duplicate screening,preprocessing equivalence and paired augmentation tests. Historical hashes are verified in the completion audit. Paper, previous figures,checkpoints, raw videos and public Git history were not changed. No GitHub upload occurred.

## Artifacts and reproduction

All paths below are relative to `experiments/phase2_validation/`:

- `configs/protocol.json`: prespecified configuration.
- `reports/initial_project_audit.md`, `split_audit.md`, `experiment_protocol.md`: audit/protocol.
- `reports/ablation_results.md`, `model_complexity.md`, `external_literature.md`, `local_comparison_table.md`: detailed findings.
- `metrics/results.csv`, `results.json`, `aggregate_results.csv`, `aggregate_results.json`: every run and aggregate.
- `metrics/benchmarks.json` and per-model/device files: raw timing values without private names.
- `figures/`: seven 300-dpi figures from saved results.
- `logs/`: local audit/training/test/benchmark/test-suite logs.
- `private/`: restricted inputs, manifests, hashes, predictions and locks; never public.
- `checkpoints/`: six selected checkpoints; never public without a separate review.

Commands were `python code/audit.py`, `python code/study.py fit`, then `python code/study.py test`, `python code/benchmark.py`, `python code/report.py` using the project virtual environment. Test/selection markers intentionally prohibit re-running the completed experiment; use a separate study directory for any future independently specified experiment.

Timing limitation: device/model order was fixed (CPU then MPS, mean pooling then LSTM), with no thermal or power-state control. Mean-pooling MPS forward timings varied substantially (5.02–18.62 ms). These measurements describe this run and do not establish an intrinsic LSTM speed advantage. End-to-end timings include decoding and differ from resident-tensor forward timings. No benchmark was repeated to select a faster result.
