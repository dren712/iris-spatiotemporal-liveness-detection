# Prespecified controlled ablation protocol

This protocol is fixed before model training or new test scores. Machine-readable settings are in `../configs/protocol.json`. Code/protocol hashes are recorded before fitting; split/inventory hashes are fixed when the metadata audit finishes. Exact counts appear in `split_audit.md` and `../metrics/split_audit.json`.

## Split and leakage controls

Re-enumerate and fully decode all source videos; compare SHA-256 against the previous inventory. Exclude only exact duplicate copies from manifests. Preserve original transitive recording-prefix/duplicate-alias groups. Add links between replay recordings sharing a filename-derived capture date and their paired bona fide recordings. Capture date is a conservative observable grouping proxy, not proof of a physical session, replay display, or subject. Dates/filenames are not neural-network inputs.

Before fitting, use 16 normalized-position frames for a content-only near-duplicate screen. On 32×32 grayscale frames, compute 63-bit low-frequency DCT hashes. Test aligned sequences and shifts −2…2, requiring ≥14 overlapping samples,mean Hamming≤2,max frame Hamming≤6,and grayscale MAE≤0.02. Candidates are conservatively linked before partitioning; they are not declared proven duplicates or removed. The screen may miss cropped, time-warped, mirrored or more strongly transformed copies. Descriptor/background similarities do not establish identity or the causal reason for past classification.

Allocate connected groups with target 60/20/20 using exhaustive assignment for the small observed group set, minimum 2 groups per partition and both labels present. Minimize squared class-count relative deviation from targets; fixed seed 42 orders deterministic ties. This objective never accesses predictions or any desired accuracy. Larger imbalanced groups can prevent exact ratios. If fewer than 6 groups exist, stop for protocol review rather than silently relaxing isolation.

All bona fide recordings share one date: complete date-disjoint evaluation of both classes is impossible with three balanced partitions. The achieved claim is replay-date/prefix/candidate isolation only. Subject-level independence could not be verified. Capture-device metadata is unavailable. Unseen replay-device performance cannot be claimed.

This is a retrospective internal re-evaluation of the same collection. Some records now in test were previously used for training or validation; none of the old learned checkpoints is reused. Only ImageNet initialization is shared. New scores remain untouched for selection, but the dataset is not a newly collected external confirmatory cohort. Group-level uncertainty cannot be characterized reliably from only a few held-out groups.

## Models and equal treatment

A: **MobileNetV3-Small + Temporal Mean Pooling**; shared 16×576 frame features→temporal arithmetic mean→Dropout 0.3→Linear 576→2.

B: existing **MobileNetV3-Small + LSTM**; shared 16×576→one unidirectional LSTM 256→Dropout 0.3→Linear 256→2.

Both: ImageNet-pretrained MobileNetV3-Small,encoder/BatchNorm frozen; 16 uniformly ordered frame indices;RGB;whole-frame area resize 224×224;float32;ImageNet normalization. No ROI,depth,quality fusion,attention,transformer or alternative loss. The comparison changes temporal aggregation and its required classifier dimensions/capacity; it does not isolate temporal order from additional head capacity.

Seeds 42,123,2026 are all retained, not searched or selected. AdamW LR0.001,weight decay0.0001,batch 4,max 15 epochs,patience 5,min_delta0;minimum validation CrossEntropyLoss selects the checkpoint (earliest on ties). No scheduler,oversampling,class weighting or architecture-dependent tuning. DataLoader uses 0 workers for simple paired RNG control. Per-example augmentation seed depends on training seed,epoch and stable local sample index, independent of model RNG. The two models therefore receive the same shuffle order and rotation/brightness/contrast draws for corresponding epochs. Random rotation±5°,brightness/contrast0.9–1.1 are shared across the 16 frames. Validation/test are deterministic.

A pretraining implementation review corrected a temporary audit-cache resize interpolation mismatch before any fitting. The interrupted audit is logged; caches are regenerated using area interpolation and an exact equivalence unit test against the existing preprocessor. No dataset or historical result changed.

## Lock and test gate

Train all six runs and select within each using validation loss only. Lock all six checkpoint hashes together, then evaluate each exactly once on the same held-out test set. The repeated-seed requirement implies six fixed checkpoint readouts, not six opportunities for model selection. An exclusive start marker prevents rerunning test. No test-based threshold,seed,checkpoint or configuration changes are permitted. All six predictions are stored privately. Images were decoded for the pretraining content audit/cache; no test tensors enter a model before the lock.

## Metrics and statistics

Replay=attack=1;Real=bona fide=0. TN=Real→Real,FP=Real→Replay,FN=Replay→Real,TP=Replay→Replay. Accuracy=(TP+TN)/n;precision=TP/(TP+FP);recall=TP/(TP+FN);specificity=TN/(TN+FP);F1=2TP/(2TP+FP+FN);APCER=FN/(TP+FN);BPCER=FP/(TN+FP);ACER=(APCER+BPCER)/2. Argmax logits,ties Real;CrossEntropyLoss consumes logits;Softmax only for confidence.

Report all per-seed metrics/confusion matrices,mean and sample SD(ddof1),and paired B−A percentage-point differences. Do not present the best seed as the main result or pool repeated predictions as independent samples. Per-run 95% Wilson accuracy intervals are nominal independent-binomial intervals; related recordings/unknown subjects violate or weaken that assumption. SeedSD measures optimization variability on one fixed split, not uncertainty across new populations. No claim of statistical significance is planned.

## Timing and complexity

Count total/trainable parameters and actual saved checkpoint bytes per run. Benchmark predetermined seed 42 for both architectures, regardless of accuracy. CPU and MPS if available,float32,batch1,eval+inference_mode,4CPUthreads,1OpenCVthread,10warmups,50timedforward calls,device synchronization. Report mean,median,sample SD,min/max and reciprocal mean videos/s. End-to-end includes the same six duration-position-selected training videos (three/class) and three repetitions per device/model, native two-pass decode/preprocess/transfer/inference/decision; excludes acquisition/model loading and does not flush OS cache. Run benchmarks sequentially without concurrent model jobs. Old timings are historical context only.

## Decision gate

After reporting, stop before any architecture redesign or paper update. Assess the direction and size of paired Accuracy/F1/ACER differences alongside seed variability and complexity. Similar results do not prove equivalence; favorable results on this small internal split do not prove generalization or causal superiority. Do not optimize toward 92% or any other desired result.
