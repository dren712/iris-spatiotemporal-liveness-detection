# Controlled ablation results

| Model | Temporal strategy | Parameters | Accuracy % | F1 % | APCER % | BPCER % | ACER % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3 + Mean Pooling | Mean of 16 frame features | 928,162 | 98.46 ± 0.00 | 98.41 ± 0.00 | 3.12 ± 0.00 | 0.00 ± 0.00 | 1.56 ± 0.00 |
| MobileNetV3 + LSTM | LSTM 256 | 1,781,538 | 96.41 ± 3.55 | 96.12 ± 3.98 | 7.29 ± 7.22 | 0.00 ± 0.00 | 3.65 ± 3.61 |

All values are observed on one fixed retrospective split; mean ± sample SD across all three training seeds. No best seed is promoted. Each checkpoint was selected using validation loss and evaluated once on test.

## All metrics

| Model | Metric | Validation mean±SD % | Test mean±SD % |
| --- | --- | --- | --- |
| MobileNetV3 + Mean Pooling | accuracy | 95.45 ± 0.00 | 98.46 ± 0.00 |
| MobileNetV3 + Mean Pooling | precision | 95.45 ± 0.00 | 100.00 ± 0.00 |
| MobileNetV3 + Mean Pooling | recall | 95.45 ± 0.00 | 96.88 ± 0.00 |
| MobileNetV3 + Mean Pooling | f1 | 95.45 ± 0.00 | 98.41 ± 0.00 |
| MobileNetV3 + Mean Pooling | specificity | 95.45 ± 0.00 | 100.00 ± 0.00 |
| MobileNetV3 + Mean Pooling | apcer | 4.55 ± 0.00 | 3.12 ± 0.00 |
| MobileNetV3 + Mean Pooling | bpcer | 4.55 ± 0.00 | 0.00 ± 0.00 |
| MobileNetV3 + Mean Pooling | acer | 4.55 ± 0.00 | 1.56 ± 0.00 |
| MobileNetV3 + LSTM | accuracy | 96.97 ± 1.31 | 96.41 ± 3.55 |
| MobileNetV3 + LSTM | precision | 97.10 ± 2.51 | 100.00 ± 0.00 |
| MobileNetV3 + LSTM | recall | 96.97 ± 5.25 | 92.71 ± 7.22 |
| MobileNetV3 + LSTM | f1 | 96.93 ± 1.47 | 96.12 ± 3.98 |
| MobileNetV3 + LSTM | specificity | 96.97 ± 2.62 | 100.00 ± 0.00 |
| MobileNetV3 + LSTM | apcer | 3.03 ± 5.25 | 7.29 ± 7.22 |
| MobileNetV3 + LSTM | bpcer | 3.03 ± 2.62 | 0.00 ± 0.00 |
| MobileNetV3 + LSTM | acer | 3.03 ± 1.31 | 3.65 ± 3.61 |

## Individual runs

| Model | Seed | Best epoch/ran | Accuracy % | Precision % | Recall % | F1 % | Specificity % | APCER % | BPCER % | ACER % | Wilson95% accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_mean | 42 | 15/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| B_lstm | 42 | 6/11 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| A_mean | 123 | 15/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| B_lstm | 123 | 3/8 | 92.31 | 100.00 | 84.38 | 91.53 | 100.00 | 15.62 | 0.00 | 7.81 | 83.22–96.67% |
| A_mean | 2026 | 15/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |
| B_lstm | 2026 | 11/15 | 98.46 | 100.00 | 96.88 | 98.41 | 100.00 | 3.12 | 0.00 | 1.56 | 91.79–99.73% |

## Paired differences

| Metric | B−A mean ± paired-seed SD (percentage points) | Seed42 /123 /2026 differences |
| --- | --- | --- |
| accuracy | -2.05 ± 3.55 | +0.00 / -6.15 / +0.00 |
| f1 | -2.30 ± 3.98 | +0.00 / -6.89 / +0.00 |
| apcer | 4.17 ± 7.22 | +0.00 / +12.50 / +0.00 |
| bpcer | 0.00 ± 0.00 | +0.00 / +0.00 / +0.00 |
| acer | 2.08 ± 3.61 | +0.00 / +6.25 / +0.00 |

Positive Accuracy/F1 differences favor LSTM; negative APCER/BPCER/ACER differences favor LSTM. No significance test was conducted. Three seeds share the same test videos and only two connected test groups; seed variability is not population uncertainty.

## Confusion matrices

| Model | Seed | Matrix [[TN,FP],[FN,TP]] |
| --- | --- | --- |
| A_mean | 42 | [[33, 0], [1, 31]] |
| B_lstm | 42 | [[33, 0], [1, 31]] |
| A_mean | 123 | [[33, 0], [1, 31]] |
| B_lstm | 123 | [[33, 0], [5, 27]] |
| A_mean | 2026 | [[33, 0], [1, 31]] |
| B_lstm | 2026 | [[33, 0], [1, 31]] |

Each matrix concerns 65 videos; no matrix pools seeds into 195 independent videos. Wilson intervals are nominal binomial descriptions, not valid subject- or date-cluster confidence guarantees. A zero seed SD is not proof of equivalence or certainty.
