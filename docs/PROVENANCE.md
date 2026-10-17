# Public-release provenance and reproducibility

The completed private study's Phase 1–6 reports, saved aggregate results, source/configuration, final checkpoint metadata and tests were reviewed. This repository is a separately assembled public release; original datasets, filenames, splits, reports, predictions, checkpoints, source archives and private paper remain in the local research workspace.

Authoritative published evidence files are `outputs/tables/final_classification_results.csv`, `computational_performance.csv`, `model_complexity.csv`, `confidence_intervals.csv`, `baseline_comparison.csv`, `outputs/experiment_results.csv`, and `outputs/results_summary.json`. Their numeric values were copied from verified Phase 4/5 evidence, not remeasured. Model count and size refer to the locked trained checkpoint. Preliminary Phase 3 timings and initial overlapping Phase 5 timing runs are not presented as final results.

The public manuscript is a separately redacted derivative: no eye frames, private recording identifiers, individual file metadata or local paths. Aggregate numbers and scientific caveats are preserved. The complete private audit documents and logs are withheld because they enumerate paths, identifiers and file hashes. The received third-party baseline and reference-paper PDF are not redistributed.

Release-only code changes:

- `scripts/train_phase4.py` snapshots the fresh run's local source/configuration, split manifests, inventory and raw source files, instead of requiring historical private Phase 3 audit files and a parent-directory baseline report. All snapshots remain ignored. It protects the current input data without importing private history.
- `scripts/benchmark_phase5.py` creates its output directory before writing. Timing/model behavior is unchanged.
- The historical-manifest integrity test skips explicitly when its private audit is absent. It is retained, not represented as passing in a public clone.
- Release tests cover the new input snapshot and change detection.

Training's original 160/34/34-size checks remain; no general new-dataset training protocol is claimed. Exact original split membership, per-video predictions and weights are not public. A fresh authorized run can execute the scripts but cannot be certified as an exact reproduction from public files alone. Full training, private inference, new accuracy measurement and benchmarking were not run during release preparation. Only the existing automated tests and release-specific checks were run.

The observed Python/dependency versions are recorded separately from the original dependency ranges. No fresh package installation was tested; other versions/platforms are not verified. ImageNet weights may require a network download. The IEEEtran source has not been compiled because no LaTeX engine was available. All rights reserved applies to original release materials; this is not an open-source license grant.
