# Experimental validation: controlled mean-pooling versus LSTM ablation

This public snapshot contains aggregate evidence, seven reviewed charts, the protocol, research source, and synthetic tests from the completed private experiment. No videos, frames, private identifiers, manifests, predictions, checkpoint hashes, trained weights, or per-video timing records are distributed.

Start with [the final report](reports/final_phase2_report.md), [the split audit](reports/split_audit.md), [the protocol](reports/experiment_protocol.md), [all metrics](reports/ablation_results.md), [complexity](reports/model_complexity.md), and [external literature](reports/external_literature.md).

Results: [CSV](metrics/results.csv), [JSON](metrics/results.json), [aggregate CSV](metrics/aggregate_results.csv), [aggregate JSON](metrics/aggregate_results.json), and [timings](metrics/benchmarks.json). All three seeds are retained. CASE C: mean pooling outperformed LSTM on aggregate; no LSTM benefit was demonstrated under this protocol. No architecture redesign or manuscript revision was performed.

## Scope and reproducibility

This is a retrospective internal evaluation: 119 training, 44 validation, and 65 test videos, with only two connected test groups. Subject-level independence could not be verified. Some new test examples were previously used in historical development. See the reports for full limitations; the seed SD is not population uncertainty.

Research scripts are preserved as used, not presented as turnkey public reproduction. `code/audit.py` requires private historical inventory, split manifests and protected-file snapshots. Training/evaluation require the resulting private cache and locks. `code/report.py` verifies withheld per-video predictions; it cannot run from this public snapshot alone. Private logs, selection locks, completion audit, and checkpoints mentioned in historical reports are intentionally absent. Checkpoint hashes and per-video timing records were removed from public JSON; aggregate metric values are unchanged. Exact accuracy reproduction requires authorized access to the withheld artifacts.

From the repository root, synthetic checks run without private data:

```sh
python -m pytest tests experiments/phase2_validation/tests -q
```

The private combined suite passed 70 tests. The public suite includes additional release tests and skips the existing private-manifest check; its final result is recorded in `PUBLICATION_AUDIT.md`. Historic reports describe the state before this subsequently authorized GitHub update; their no-upload statements refer to the original experiment, not this publication.

The manuscript and historical results are preserved. This update is evidence for a later paper revision, not a revised paper. All rights reserved; see the repository LICENSE.
