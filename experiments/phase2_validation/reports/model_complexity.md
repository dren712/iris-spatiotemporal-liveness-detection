# Measured model complexity and timing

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

Hardware: Apple M5 Pro; RAM bytes: 25769803776; platform: macOS-26.5-arm64-arm-64bit; torch: 2.14.1; OpenCV: 4.14.0.

Seed42 chosen before scores; same six training videos; native two-pass decoder, no processed cache for e2e; warm process; OS cache not flushed; acquisition and model loading excluded; sequential with no other model jobs

Same batch 1 / 16 frames / 224×224 / float32, 10 warmups, 50 forward measurements; 18 end-to-end video runs per model/device. Timing bars show sample SD; throughput is reciprocal mean latency in videos/s, not capture FPS. Checkpoints include metadata and buffers, no optimizer state. Trainable totals reflect frozen encoders. These are newly measured, not copied from historical timings. FLOPs and isolated peak memory were not measured.

Timing limitation: device/model order was fixed (CPU then MPS, mean pooling then LSTM), with no thermal or power-state control. Mean-pooling MPS forward timings varied substantially (5.02–18.62 ms). These measurements describe this run and do not establish an intrinsic LSTM speed advantage. End-to-end timings include decoding and differ from resident-tensor forward timings. No benchmark was repeated to select a faster result.
