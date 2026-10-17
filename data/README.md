# Restricted research data

The iris videos and derived images are private biometric research material and are intentionally excluded from GitHub. This repository grants no access or redistribution rights to them. It also excludes per-video predictions, inventories, original filenames, split manifests, sample montages, source hashes and frame caches.

Authorized local use expects:

```text
data/raw/real/   # original bona fide videos
data/raw/fake/   # original replay videos
```

Create those directories locally and provide only data you are authorized to process. Do not rename original recordings when a naming convention supports leakage/grouping analysis. The inventory script accepts MP4, MOV and AVI (see the source for the complete extension set). The configured D-number prefix grouping is specific to the original collection and is not a validated subject identifier. Review grouping and labels for any other collection.

The recorded study used 234 readable source videos and 228 unique videos, with partitions of 160/34/34. Exact private split membership is not public. The existing training verification deliberately checks these partition sizes; adapting to another study requires a separately documented protocol. Never describe such a study as an exact reproduction of the withheld evaluation.

Local inventory and splitting commands write identifiers and absolute paths into ignored files under `outputs/` and `data/splits/`. These generated files are private even though the code is public. Sequence visualization also generates private images; those destinations are ignored. Do not force-add ignored files.
