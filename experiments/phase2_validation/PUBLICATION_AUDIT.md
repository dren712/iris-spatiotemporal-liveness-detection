# Public experimental-validation update

This publication was explicitly authorized after the private experimental study was completed. It adds the controlled three-seed mean-pooling/LSTM comparison without changing the manuscript or historical result artifacts.

Included: eight aggregate reports, the protocol, seven aggregate figures, aggregate/per-run metrics, epoch histories, research code, and synthetic tests. The repository README now distinguishes the subsequent ablation from the historical 34-video evaluation and reports the unfavorable aggregate LSTM result.

Withheld: biometric inputs/frames/tensors, original filenames and source hashes, private inventories/manifests/predictions, selection locks, checkpoints, private logs, and per-video end-to-end timing records. Public results JSON omits checkpoint hashes; all remaining per-run result values were compared against the private original and are unchanged. Timing summaries and model-only timing samples are retained. No accuracy, seed, checkpoint, or reported observation was selected or altered for publication.

Validation:

- Public combined suite: **71 passed, 1 skipped**. The skip is the existing private-manifest audit test, whose required artifacts are intentionally withheld.
- Explicit artifact allowlist and common credential/private-path scan passed.
- Public experiment text was additionally checked against the actual private inventory filenames, paths, and source hashes: no matches.
- The seven figures contain aggregate charts, not biometric sample imagery, and were visually reviewed during the study.
- Existing manuscript and historical output files are unchanged by this update.

The experiment scripts retain dependencies on withheld private study artifacts. Their inclusion does not imply that the private results can be reproduced from a public clone alone. Historical reports' no-upload statements describe the original experiment state; this document records the later authorized publication. The private study's completion audit and hash locks remain local.

All rights reserved; the existing repository LICENSE is unchanged.
