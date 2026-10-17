# Selected aggregate research evidence

Included tables and plots were copied from the verified completed study without changing numerical values. `results_summary.json` contains only aggregate fields from Phase 5; a local audit-count field was removed. The CSV, Markdown and LaTeX tables carry identical measurements. These records are evidence, not model weights or a runnable dataset.

Only six explicitly reviewed plots are public: two confusion matrices, loss and accuracy curves, latency, and probability histograms. They contain aggregate statistics and no eye imagery or individual recording identifiers. Published comparison values retain their reported discrepancies; they are not controlled head-to-head results.

Excluded: all weights, intermediate checkpoints, per-video predictions and timings, inventories, source hashes, original manifests, logs, frame caches, real/fake sequence montages, source previews, and validation-error imagery.

The locked trained checkpoint is 7,257,355 bytes (7.26 decimal MB), technically small enough for GitHub, but it was trained on restricted biometric data and has no separate public distribution license. It remains local; no weights or optimizer state are included. Releasing it later would require a distinct rights/privacy decision. Intermediate weights and the ImageNet download cache are also omitted.
