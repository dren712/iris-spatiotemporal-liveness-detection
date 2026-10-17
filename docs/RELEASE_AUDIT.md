# Public release audit

## Scope and upload contents

This separate release contains the original implementation and configurations, portable run entry points, synthetic tests, documentation, all-rights-reserved notice, author/citation information, a redacted IEEEtran source, selected aggregate tables and six safe charts. No existing repository was copied or overwritten. The legacy baseline's nested Git history is outside the release.

The original workspace was recursively inventoried: 62,919 files across the project, reference data, dependencies and baseline trees before the release copy. It contained 234 MP4 source videos and 40 AVI fixtures, private still images, resized frame tensors, intermediate weights and environment dependencies. No RAR or ZIP was found within that workspace inventory; original dataset archives outside it remain untouched and are never part of the release. A dependency certificate bundle is not a project SSH/private key and is excluded with the environment. Full path inventories are private and not committed.

Excluded: raw/processed data, private still-image/reference datasets, per-video predictions and inventories, private manifests/IDs/hashes, eye-image figures, source previews, audit contact sheets, all checkpoints/optimizer states, pretrained caches, logs, virtual environments, dependencies, temporary files, baseline history and copyrighted reference PDF. The local 7.26 MB checkpoint was reviewed for size and retained privately, not uploaded.

## Verification

- Original project suite: **61 passed**.
- Public-release suite: **62 passed, 1 skipped**. The skip is explicitly the original private-manifest integrity test; two new tests verify fresh-run snapshots and changed-input rejection.
- Imports, configuration loading, citation YAML, documented CLI arguments and public manuscript figure paths passed. The MPS probe entry point was inspected without running a new benchmark.
- No training, full private inference, dataset preparation or benchmark was executed during release preparation.
- Only aggregate charts were included; no recording imagery or filenames are present.
- `.gitignore` excludes private data, images/tensors, videos, archives, secrets, weights, caches and generated outputs; safe aggregate artifacts are individually allowed.
- `scripts/check_public_release.py --staged` inspects actual index blobs for blocked files, unreviewed outputs, local home paths, recording IDs and common credentials. Git status/ls-files and staged diff are reviewed before committing.
- Secret scans are heuristic, not proof against all forms of secrets. Any dependency examples found in the full workspace are excluded from the release.

The original completed artifacts are preserved. Public tables/plots are byte-for-byte copies of reviewed originals; aggregate summary fields preserve existing measurements. The public paper redacts private image/identifier material without changing numerical results. Git stage checks are repeated immediately before the initial commit; the final commit/tree is checked before upload.

## Reproducibility and rights limits

The public clone has no dataset, original manifests or weights, so exact original-result reproduction is unavailable without separately authorized access. The documented training workflow preserves the study's 160/34/34-size check. Fresh dependency installation and other platforms were not verified; observed versions and compatible ranges are distinguished. No LaTeX compiler was available, so source structure is checked but PDF rendering is not. Authorship is supplied by the project owner; affiliations/contact details are omitted. All rights reserved was explicitly selected; no general reuse license is granted.
