# Experimental protocol and matrix

## Source and design rationale

Model definitions are transcribed from the uploaded `Update_greennet-all-datasets-train-validation-test.ipynb`, zero-based cells 8 and 10. Reference training recipes use its cells 13, 19, 23, 28, 33; the matched grayscale/initialization controls follow the V5 notebooks' cells 111–113; matched CIFAR-10 width and recipe follow the `2-greennet-r2c1-r2c6-5seed-matchedcifar-staticptq.ipynb` cells 79–80. This is a new controlled execution, not a numerical reproduction guarantee. No additional frontier model is included: the six established architectures directly answer the original comparisons. The primary architecture comparison preserves distinct architecture-specific recipes; matched controls reduce specific confounds, not every confound.

| Dataset | Train | Validation | Official test | Epochs | Recovery epochs |
|---|---:|---:|---:|---:|---:|
| MNIST | 55,000 | 5,000 | 10,000 | 10 | 5 |
| Fashion-MNIST | 55,000 | 5,000 | 10,000 | 30 | 10 |
| CIFAR-10 | 45,000 | 5,000 | 10,000 | 40 | 15 |

Class-stratified 500 validation examples per class from the official training partition, partition seed 2026. Training augmentation: none for MNIST, horizontal flip for Fashion-MNIST, crop/flip/color jitter/Cutout(16) for CIFAR-10. Validation, test and calibration are deterministic. Full train/validation indices, split SHA-256, raw data and label hashes are saved. Validation/test are distinct; test is not loaded by training functions. Historical test exposure is acknowledged, not erased.

## Architectures and recipes

GreenNet: 16-channel base grayscale, 64-channel base CIFAR-10; 12,698 and 174,794 parameters. Adapted TinyML ResNet-8: scratch, width 26 (204,058 grayscale / 204,526 CIFAR parameters); parameter-matched width 24 on CIFAR (174,490). The four transferred baselines use TorchVision ImageNet1K V1 internal backbone weights; reinitialize input convolution and 10-class head. The input convolution uses stride 1 for small inputs. Pretrained initialization is controlled separately by training MobileNetV2 with and without internal weights with otherwise matching settings. No official MLPerf Tiny submission or physical MCU experiment.

| Recipe | Optimizer, schedule, settings |
|---|---|
| Reference GreenNet and TinyML MNIST | SGD Nesterov 0.9, LR 0.05, WD 1e-4, 1-epoch warm-up/cosine |
| Reference GreenNet and TinyML Fashion | SGD Nesterov, LR 0.05, WD 1e-4, 2-epoch warm-up/cosine floor 1%, clip 1.0 |
| Reference GreenNet/TinyML CIFAR; matched capacity/initialization CIFAR | SGD Nesterov, initial LR .01, OneCycle peak .05, WD 5e-4, smoothing .1, clip 1.0 |
| Reference pretrained baselines | Adam LR 1e-3, WD 1e-4, cosine eta_min 1e-6; CIFAR smoothing .1; otherwise 0 |
| Matched grayscale | SGD Nesterov, initial LR .01, OneCycle peak .05, WD 1e-4, clip 1.0, batch 128 |
| KD | Scratch GreenNet, frozen validation-selected MobileNetV2 teacher, SGD Nesterov .05, WD 1e-4, 3-epoch warm-up/cosine; CE + T² KL; initial alpha grid, linearly scheduled to 0.3 |
| Pruning recovery | Adam .0001, no WD, fixed dataset budget 5/10/15 epochs for all models, including epoch zero as a legitimate candidate |

The uniform recovery budget is a deliberate methodological correction to prior varying budgets. KD grid uses **validation accuracy**, not the old winning hyperparameters. Each pruning ratio starts independently from the same reference checkpoint. Structural targets are nominal channel ratios; actual parameter reduction is measured. Static PTQ uses 32 training samples per class, training-only selection seed 2026, deterministic transforms. Dynamic quantization is supported Linear-only; static FX PTQ requires observed quantized Conv and Linear operators. No claim of all-INT8 inference.

## Default job matrix

`default_experiment_matrix.json` and `.csv` enumerate the exact default 350 jobs, including recipe parameters and dependencies. Runtime `experiment_plan.json` reflects user-edited settings.

| Stage | Count | Selection scope |
|---|---:|---|
| Original reference (6 × 3 seed-42 plus 36 extra seed fits) | 54 | All selected by validation; 45-run subset for primary paired inference |
| Separate controlled grayscale | 30 | 3 × 2 × 5 |
| Parameter-matched CIFAR | 10 | 2 × 5 |
| Initialization-controlled CIFAR | 10 | 2 × 5 |
| KD grid | 48 | 16 candidates per dataset; select winner on validation only; deterministic tie order T then alpha |
| Unstructured | 90 | 6 × 3 × 5 ratios (10–50%) |
| Structured | 90 | same |
| Dynamic INT8 | 9 | 3 core models × 3 datasets |
| Static PTQ | 9 | same |
| **Total** | **350** | Default; job list regenerated from config |

Primary benchmark: six original models, one validation-selected KD GreenNet, and 30%-unstructured/structured/dynamic/static for three core architectures, 19 rows per dataset. All 104 train/control fits + 3 KD winners + 18 primary pruning + 18 quantization = 143 final-test configurations when complete. Other pruning and KD candidates are validation-only. Five primary seeds are paired by dataset and model; separate cohorts not pooled. The fixed test prediction order uses original sample IDs.

## Metrics and analysis

Accuracy/precision/recall/F1 are fractions unless label explicitly percent; ROC-AUC is macro one-vs-rest. Serialized model size = state-dict bytes (decimal MB and binary MiB separately); architecture counts, dense MACs from ptflops `pytorch` convention, separate conv+linear MAC diagnostic, quantized rows may use clearly identified FP32 reference counts. CPU timing is native PyTorch batch one, one thread, 10 warmups and 100 timed passes × 3 interleaved rounds, synchronized GPU timing separately. Identical synthetic FP32 contiguous inputs across same shape to avoid dataset-image confounding. This differs deliberately from old validation-image timing. Denormal settings predeclared. Isolated process RSS includes Python/data/runtime; largest leaf output is not peak live activation or SRAM usage. 1 MiB threshold is a file storage screen only. No ONNX backend or board implementation.

Green Score = A^gamma / exp(sum(w_i log(C_i/Cref_i))), with Aref=1, Eref=0.001 kg, Sref=1 MB, Lref=1 ms. Use target-task training+validation emissions (KD student only; compressed variants reference base fit) and separately report compression/teacher costs; no zero substitution for missing energy. Both 66-weight-simplex × 5 exponent grids, main {0.5,1,2,3,5}, extended {1,2,4,8,16}; winners conditional not probabilities. Historical pretraining allocations are hypothetical 12/64/240 kg with reuse 1e3–1e6 (3^4 independently assigned scenarios at each reuse); no measured historical inventories. Accuracy constraints based on final test are retrospective descriptive illustrations only, never model selection.

Seed-based bootstrap CI and signed paired t, dz, exact sign-flip, Holm by predefined family (6 primary, 4 grayscale, 1 capacity, 1 initialization). At five pairs exact two-sided sign-flip minimum 0.0625 if all differences nonzero. A zero-variance paired t is undefined; no fabricated p. McNemar b=GreenNet incorrect/comparator correct, c=GreenNet correct/comparator incorrect; exact binomial p and continuity-corrected chi-square. Holm across all 54 comparisons only when complete. Non-significance is not equivalence.
