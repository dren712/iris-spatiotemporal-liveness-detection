# Split audit — aggregate findings only

## Verified inventory and historical isolation

Fresh full sequential decoding and byte hashes confirm 234 readable source videos (117 Real, 117 Replay), 0 unreadable files and unchanged source hashes. Exact deduplication retains 228 representatives (112 Real, 116 Replay), excluding 6 redundant copies from manifests only. All originals remain intact. Historical partitions remain 160/34/34 and pass exact-hash/path/prefix-group isolation. Subjects and replay devices are not documented.

## What could make the old result easier?

One bona fide capture date is shared across all old partitions. Of 10 replay filename capture dates, 6 span multiple old partitions. Therefore recording-prefix isolation did not test unseen replay acquisition dates. Date differences are correlated with class, and all videos have the same resolution and a narrow frame-rate range. Related capture conditions or display/background cues could generalize across the old split. This is a plausible confound, not a proven explanation of its 100% result.

The predeclared content-only screen found **0 strict near-duplicate candidates** among 228 unique videos, including 0 across old splits. It used 16 DCT-hashed grayscale frames with ±2 sample shifts and strict pixel-distance checks. Nearest mean aligned hash-distance minimum/median/maximum were 13.0/19.625/26.25 bits out of 63; these are image-content descriptors, not identity measurements. Cross-old-split outer-frame grayscale MAE minimum/median/maximum were 0.06869/0.21238/0.52136 on [0,1]. The outer frame is not a segmented background and these distances do not establish whether the same room or display recurs. No identities were inspected. Absence of candidates is not proof against re-encoding/cropping/time-warping/partial-overlap or visually related captures.

Source review found filenames used only for manifest bookkeeping/grouping, not tensor inputs. Preprocessing is fixed RGB/area-resize/ImageNet normalization, with no fitted statistics across splits. Augmentations are training-only and sequence-consistent. Old pixel caches are split-specific and source-hashed; no code evidence of cross-split learned features or test-based checkpoint selection was found. Unknown subject overlap and capture/session confounding remain unresolved. No causal claim explains the prior perfect test outcome.

## New fixed split

Replay-date links merge the original transitive prefix/exact-alias graph into 8 connected groups. The seed 42 exhaustive class-balance objective, with at least 2 groups/partition and nominal 60/20/20 targets, produces:

| Partition | Real | Replay | Total | Connected groups | Replay dates |
|---|---:|---:|---:|---:|---:|
| Training | 57 | 62 | 119 | 3 | 5 |
| Validation | 22 | 22 | 44 | 3 | 3 |
| Test | 33 | 32 | 65 | 2 | 2 |

The target proportions cannot be met exactly because acquisition groups are large and indivisible. Group integrity has priority. Actual proportions are approximately 52.19/19.30/28.51%. Reversing input inventory order produces identical membership. Path, exact-hash, original prefix, added near-candidate and replay-date isolation checks pass. No prediction/accuracy enters allocation.

**Subject-level independence could not be verified.** All bona fide videos still share one date across partitions: this is replay-date-disjoint evaluation, not fully session/subject/device-disjoint evaluation. Holding out all dates of both classes would leave no feasible three-way balanced split. Only 2 connected groups support the 65-video test set, so video-wise uncertainty remains nominal and likely optimistic for new groups.

## Retrospective reuse disclosure

New test membership includes 46 videos from the old training partition, 6 from old validation and 13 from old test. New models are trained from ImageNet initialization only, not old study checkpoints. No new test score is used for tuning, but the collection has already informed prior development. This is an exploratory internal ablation with a stronger acquisition-date partition, not independent external confirmation. More independent acquisitions, verified subjects and replay-device metadata remain necessary.

Private manifests, cache tensors, identities-as-unknown metadata and file hashes remain in the local private directory and are not reproduced here. Machine-readable aggregate audit: `../metrics/split_audit.json`. Protocol and split are locked before fitting.
