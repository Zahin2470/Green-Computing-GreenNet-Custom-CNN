
<div align="center">
  <img
    src="https://capsule-render.vercel.app/api?type=waving&color=0:0D9488,100:34D399&height=220&section=header&text=%F0%9F%8C%BF%20GreenNet&fontSize=62&fontColor=FFFFFF&fontAlignY=38&desc=Compact%20CNN%20for%20Sustainable%20Edge%20AI&descAlignY=62"
    width="100%"
    alt="🌿 GreenNet — Compact CNN for Sustainable Edge AI"/>

  <h2>GreenNet: Design-Time Compactness Outperforms Post-Hoc Compression for Sustainable Edge AI with Comprehensive Multicriteria Evaluation</h2>
  <p><em>Research manuscript — Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh</em></p>
  <a href="https://www.kaggle.com/code/mdabrarhossainzahin/greennet-cnn-green-computing"><img src="https://img.shields.io/badge/Kaggle-Research%20Notebook-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle notebook"/></a>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/CodeCarbon-Emission%20Estimation-2ea043?style=flat-square" alt="CodeCarbon estimates"/>
  <img src="https://img.shields.io/badge/Benchmarks-3-0d9488?style=flat-square" alt="Three benchmarks"/>
  <img src="https://img.shields.io/badge/Multi--seed%20experiments-5%20seeds-64748b?style=flat-square" alt="Five seeds"/>
</div>

---

## Overview

GreenNet is a compact, from-scratch convolutional neural network (CNN) built on depthwise-separable residual blocks. This research examines whether architectural compactness can offer favorable accuracy–resource trade-offs relative to pretrained CNNs, their post-hoc compressed variants, and a dedicated from-scratch TinyML-oriented comparator.

The evaluation integrates classification performance, parameter count, serialized model size, dense multiply–accumulate operations (GMACs), host-CPU inference latency, CodeCarbon-estimated target-task training emissions, and a dimensionless multicriteria Green Score. It further investigates knowledge distillation, mask-preserving unstructured pruning, dependency-aware structured channel pruning, and calibrated static post-training quantization (PTQ).

## Highlights

<div align="center">
<table>
<tr>
<td align="center" width="25%"><h2>122.5×</h2><b>Storage ratio</b><br/><sub>MobileNetV2 / GreenNet, grayscale FP32 benchmark</sub></td>
<td align="center" width="25%"><h2>79.4%</h2><b>Lower estimated CO₂</b><br/><sub>Maximum target-task reduction vs MobileNetV2</sub></td>
<td align="center" width="25%"><h2>41.2%</h2><b>Fewer dense GMACs</b><br/><sub>Parameter-matched CIFAR-10 comparison</sub></td>
<td align="center" width="25%"><h2>69.1%</h2><b>PTQ storage reduction</b><br/><sub>Maximum in the held-out benchmark experiment</sub></td>
</tr>
</table>
</div>

- **12,698–174,794 parameters** and **0.0750–0.7330 MB** of serialized FP32 storage in the revised seed-42 benchmark.
- **99.12%, 91.33%, and 86.03%** held-out accuracy on MNIST, Fashion-MNIST, and CIFAR-10, respectively.
- **88.26% in validation, 87.60% held-out test accuracy** on CIFAR-10 after knowledge distillation, with unchanged student parameter count and dense GMACs but additional training emissions.
- **0.242 percentage-point** mean accuracy deficit against a parameter-matched scratch ResNet-8 on CIFAR-10, accompanied by 41.2% fewer dense GMACs and 6.5% lower mean estimated training emissions.

## Research contributions

| Component | Contribution |
| --- | --- |
| Compact architecture | Depthwise-separable residual CNN trained from scratch; dataset-specific capacity. |
| Benchmarking | Six original architectures (GreenNet, scratch TinyML ResNet-8, and four pretrained baselines), with 19 configurations per dataset in the revised reference tables. |
| Controlled comparisons | Five-seed grayscale comparisons, parameter-matched CIFAR-10 architecture comparison, and MobileNetV2 initialization control. |
| Knowledge distillation | Frozen MobileNetV2 teacher, temperature and soft-loss weight ablation, and explicit accuracy–emission trade-off. |
| Pruning | Global L1 masks retained during recovery; dependency-aware structured L2 channel removal; 10%–50% target sweeps. |
| Quantization | Linear-only dynamic INT8 and calibrated static PTQ of supported convolutional and linear modules. |
| Sustainability assessment | Normalized Green Score, deterministic preference sensitivity, accuracy constraints, Pareto analysis, and hypothetical pretraining-carbon allocation. |
| Statistical analysis | Five-seed matched comparisons, signed paired effect sizes, bootstrap intervals, Holm adjustment, exact sign-flip tests, and per-sample McNemar comparisons. |
| Explainability | Qualitative Grad-CAM feature-localization analysis. |
| Deployment-oriented assessment | Host-CPU timing and serialized file-size screening, with explicit limits on physical-device interpretation. |

## Datasets and architecture

| Dataset | Input type | Classes | Official training / test | GreenNet parameters | FP32 size (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) | Grayscale digits | 10 | 60,000 / 10,000 | 12,698 | 0.0750 |
| [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) | Grayscale apparel | 10 | 60,000 / 10,000 | 12,698 | 0.0750 |
| [CIFAR-10](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python) | RGB objects | 10 | 50,000 / 10,000 | 174,794 | 0.7330 |

GreenNet uses depthwise-separable residual blocks to reduce dense computation and parameter storage. The grayscale configurations use a base channel setting of 16, while the CIFAR-10 configuration uses 64, as described in the manuscript's dashboard implementation. Global average pooling and a task-specific classifier provide the final predictions.

The competing architectures are task-adapted TinyML ResNet-8 (trained from scratch), MobileNetV2, MobileNetV3-Small, EfficientNet-B0, and ShuffleNetV2. The TinyML comparator is MLPerf Tiny-inspired, not an official MLPerf Tiny submission. Pretrained baselines use transferred ImageNet weights in the relevant backbone layers.

## Experimental protocols and cohorts

The revised study includes distinct executions. They are reported separately because checkpoint selection, optimization, profiling conditions, and carbon-monitoring boundaries may differ.

| Cohort | Scope | Interpretation |
| --- | --- | --- |
| Revised seed-42 benchmark | 19 configurations × 3 datasets; validation-selected checkpoints and held-out test evaluation | Main single-run accuracy/resource tables, KD, selected compression and Green Score results |
| Original five-seed statistical cohort | 3 architectures × 3 datasets × 5 seeds = 45 model–seed results | Historical test-selected reference evidence; descriptive and exploratory, not unbiased held-out generalization estimates |
| Validation-controlled grayscale | 3 architectures × 2 datasets × 5 seeds = 30 runs | Fixed stratified split, matched optimization, held-out test accuracy |
| Controlled CIFAR-10 | Two separate two-model comparisons × 5 seeds = 20 runs | Parameter matching and initialization control; independent carbon-monitoring boundaries |
| Pruning ablations | Separate seed-42 validation-based sweeps, including 90 unstructured configurations | Validation accuracy, sparsity, regrowth, structural reduction |
| Additional host profiling | 21 configurations × 100 timed forward passes per configuration | Separate latency/storage measurements, not replacements for the Green Score benchmark inputs |

### Validation and training configuration

| Setting | Reference GreenNet | Reference pretrained baselines |
| --- | --- | --- |
| Optimizer | Nesterov SGD, momentum 0.9 | Adam, learning rate 0.001, betas (0.9, 0.999) |
| Configured learning rate | 0.05 (MNIST/Fashion-MNIST), 0.01 (CIFAR-10) | 0.001 |
| Scheduler | Linear warm-up + cosine decay (grayscale); OneCycleLR peak 0.05 (CIFAR-10) | CosineAnnealingLR, minimum 0.000001 |
| Weight decay | 0.0001 (grayscale), 0.0005 (CIFAR-10) | 0.0001 |
| Label smoothing | 0 (grayscale), 0.1 (CIFAR-10) | 0 |
| Training epochs | 10 / 30 / 40 (MNIST / Fashion-MNIST / CIFAR-10) | Same dataset-specific budgets |
| Recovery fine-tuning | 5 / 10 / 15 epochs | Same dataset-specific budgets |

These are the manuscript's reference architecture-specific settings, not a claim of matched optimization across all architectures. The separate grayscale controlled experiments use SGD-Nesterov (0.9), OneCycleLR (peak LR 0.05), weight decay 0.0001, batch size 128, and a fixed stratified 55,000/5,000 training/validation split (split seed 2026). The controlled CIFAR-10 pairs use a fixed stratified 45,000/5,000 split, matched augmentation and SGD-Nesterov/OneCycleLR settings within each pair, and 40 epochs. The official 10,000-image test partition is reserved for final evaluation in these controlled experiments.

The five matched training seeds are `42, 123, 246, 456, 1024`. Reference and ablation runs use seed 42. Where the original test-selected results are retained, they are explicitly identified as historical reference results rather than leakage-controlled estimates.

## Held-out benchmark results

### Accuracy at a glance

The following values come from the revised validation-selected **seed-42 held-out benchmark**, not the separate five-seed means.

| Model | MNIST (%) | Fashion-MNIST (%) | CIFAR-10 (%) | Parameters (grayscale / CIFAR-10) |
| --- | ---: | ---: | ---: | ---: |
| GreenNet | 99.12 | 91.33 | 86.03 | 12,698 / 174,794 |
| GreenNet + KD | 99.22 | 91.45 | 87.60 | 12,698 / 174,794 |
| TinyML ResNet-8 (Scratch) | 99.41 | 92.75 | 86.47 | 204,058 / 204,526 |
| MobileNetV2 (Full) | 99.43 | 93.83 | 92.33 | 2,236,106 / 2,236,682 |
| MobileNetV3-Small (Full) | 99.43 | 92.72 | 88.67 | 1,527,818 / 1,528,106 |
| EfficientNet-B0 (Full) | 99.35 | 94.36 | 93.27 | 4,019,782 / 4,020,358 |
| ShuffleNetV2 (Full) | 99.32 | 93.69 | 90.40 | 1,263,422 / 1,263,854 |
| GreenNet Unstructured 30% | 99.10 | 91.26 | 86.57 | 12,698 / 174,794 |
| GreenNet Structured 30% | 97.92 | 88.91 | 83.61 | 6,533 / 87,277 |
| GreenNet Dynamic INT8 | 99.14 | 91.31 | 86.03 | 12,698 / 174,794 |
| GreenNet Static PTQ INT8 | 99.07 | 90.91 | 85.77 | 12,698 / 174,794 |

### Resource comparison: original architectures

CO₂ is the estimated target-task training and validation cost, not historical pretraining, device inference, or a full lifecycle inventory. Latencies are host-CPU measurements. The table reports parameter counts and storage for each task, rather than using grayscale values for CIFAR-10.

| Dataset | Architecture | Parameters | Dense GMACs | Size (MB) | CPU latency (ms) | CO₂ (g) | Green Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | GreenNet | 12,698 | 0.001003 | 0.0750 | 1.5335 ± 0.0992 | 0.281 | 3.1104 |
| MNIST | TinyML ResNet-8 (Scratch) | 204,058 | 0.024977 | 0.8362 | 2.1384 ± 0.1361 | 0.447 | 1.0711 |
| MNIST | MobileNetV2 (Full) | 2,236,106 | 0.023068 | 9.1886 | 8.1267 ± 0.3793 | 1.368 | 0.2127 |
| Fashion-MNIST | GreenNet | 12,698 | 0.001003 | 0.0750 | 1.5393 ± 0.1154 | 0.970 | 1.8951 |
| Fashion-MNIST | TinyML ResNet-8 (Scratch) | 204,058 | 0.024977 | 0.8362 | 2.2383 ± 0.2181 | 1.461 | 0.6632 |
| Fashion-MNIST | MobileNetV2 (Full) | 2,236,106 | 0.023068 | 9.1886 | 56.8716 ± 1.5370 | 4.121 | 0.0727 |
| CIFAR-10 | GreenNet | 174,794 | 0.016641 | 0.7330 | 2.6735 ± 0.1927 | 3.394 | 0.4575 |
| CIFAR-10 | TinyML ResNet-8 (Scratch) | 204,526 | 0.033101 | 0.8381 | 2.8554 ± 0.7053 | 4.054 | 0.4054 |
| CIFAR-10 | MobileNetV2 (Full) | 2,236,682 | 0.026055 | 9.1909 | 62.4781 ± 1.3925 | 5.412 | 0.0633 |

### Complete benchmark tables (57 configurations)

Expand the tables below for all 19 variants per dataset. Accuracy and precision are expressed as percentages; ROC-AUC is a unitless fraction. Parameter/GMAC values for quantized variants describe their corresponding dense architectures, not measured INT8 hardware operations. The benchmark Green Scores for pruned and quantized variants exclude incremental compression-stage emissions, which are disclosed separately below. KD student-training estimates include the distillation training stage but exclude separately trained teacher cost.

<details>
<summary><b>MNIST — 19 configurations</b></summary>

| Model | Acc. (%) | Precision (%) | ROC-AUC | Params | GMACs | Size (MB) | CPU ms (mean ± SD) | CO₂ (kg) | Green Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GreenNet | 99.12 | 99.12 | 0.9999 | 12,698 | 0.001003 | 0.0750 | 1.5335 ± 0.0992 | 0.000281 | 3.1104 |
| GreenNet + KD | 99.22 | 99.22 | 0.9999 | 12,698 | 0.001003 | 0.0750 | 1.6378 ± 0.1956 | 0.000610 | 2.3538 |
| TinyML ResNet-8 (Scratch) | 99.41 | 99.42 | 1.0000 | 204,058 | 0.024977 | 0.8362 | 2.1384 ± 0.1361 | 0.000447 | 1.0711 |
| MobileNetV2 (Full) | 99.43 | 99.43 | 1.0000 | 2,236,106 | 0.023068 | 9.1886 | 8.1267 ± 0.3793 | 0.001368 | 0.2127 |
| MobileNetV3-Small (Full) | 99.43 | 99.43 | 1.0000 | 1,527,818 | 0.005247 | 6.2446 | 6.2693 ± 0.9223 | 0.000974 | 0.2954 |
| EfficientNet-B0 (Full) | 99.35 | 99.34 | 1.0000 | 4,019,782 | 0.030886 | 16.3770 | 11.9675 ± 0.6450 | 0.001995 | 0.1359 |
| ShuffleNetV2 (Full) | 99.32 | 99.32 | 1.0000 | 1,263,422 | 0.011087 | 5.2268 | 12.9917 ± 0.5873 | 0.001039 | 0.2404 |
| GreenNet Unstructured 30% | 99.10 | 99.09 | 0.9999 | 12,698 | 0.001003 | 0.0750 | 1.4942 ± 0.1462 | 0.000281 | 3.1367 |
| MobileNetV2 Unstructured 30% | 99.41 | 99.42 | 0.9999 | 2,236,106 | 0.023068 | 9.1886 | 7.9189 ± 0.6620 | 0.001368 | 0.2145 |
| TinyML ResNet-8 Unstructured 30% | 99.50 | 99.51 | 1.0000 | 204,058 | 0.024977 | 0.8362 | 2.1201 ± 0.1435 | 0.000447 | 1.0751 |
| GreenNet Structured 30% | 97.92 | 97.93 | 0.9997 | 6,533 | 0.000549 | 0.0485 | 1.4887 ± 0.1580 | 0.000281 | 3.5886 |
| MobileNetV2 Structured 30% | 99.26 | 99.26 | 1.0000 | 1,115,776 | 0.011771 | 4.6617 | 9.1193 ± 0.4322 | 0.001368 | 0.2562 |
| TinyML ResNet-8 Structured 30% | 99.35 | 99.37 | 1.0000 | 98,362 | 0.012098 | 0.4130 | 1.5477 ± 0.0941 | 0.000447 | 1.5083 |
| GreenNet Dynamic INT8 | 99.14 | 99.14 | 0.9999 | 12,698 | 0.001003 | 0.0730 | 1.6290 ± 0.1262 | 0.000281 | 3.0764 |
| MobileNetV2 Dynamic INT8 | 99.43 | 99.43 | 1.0000 | 2,236,106 | 0.023068 | 9.1466 | 8.8488 ± 0.5043 | 0.001368 | 0.2071 |
| TinyML ResNet-8 Dynamic INT8 | 99.41 | 99.42 | 1.0000 | 204,058 | 0.024977 | 0.8331 | 2.2114 ± 0.1317 | 0.000447 | 1.0605 |
| GreenNet Static PTQ INT8 | 99.07 | 99.07 | 0.9999 | 12,698 | 0.001003 | 0.0430 | 1.2425 ± 0.0811 | 0.000281 | 4.0134 |
| MobileNetV2 Static PTQ INT8 | 99.46 | 99.46 | 1.0000 | 2,236,106 | 0.023068 | 2.6487 | 5.9391 ± 0.5379 | 0.001368 | 0.3575 |
| TinyML ResNet-8 Static PTQ INT8 | 99.39 | 99.40 | 1.0000 | 204,058 | 0.024977 | 0.2336 | 1.6173 ± 0.1295 | 0.000447 | 1.7981 |

</details>

<details>
<summary><b>Fashion-MNIST — 19 configurations</b></summary>

| Model | Acc. (%) | Precision (%) | ROC-AUC | Params | GMACs | Size (MB) | CPU ms (mean ± SD) | CO₂ (kg) | Green Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GreenNet | 91.33 | 91.32 | 0.9943 | 12,698 | 0.001003 | 0.0750 | 1.5393 ± 0.1154 | 0.000970 | 1.8951 |
| GreenNet + KD | 91.45 | 91.41 | 0.9946 | 12,698 | 0.001003 | 0.0750 | 1.6741 ± 0.3513 | 0.001936 | 1.4653 |
| TinyML ResNet-8 (Scratch) | 92.75 | 92.73 | 0.9961 | 204,058 | 0.024977 | 0.8362 | 2.2383 ± 0.2181 | 0.001461 | 0.6632 |
| MobileNetV2 (Full) | 93.83 | 93.85 | 0.9966 | 2,236,106 | 0.023068 | 9.1886 | 56.8716 ± 1.5370 | 0.004121 | 0.0727 |
| MobileNetV3-Small (Full) | 92.72 | 92.72 | 0.9953 | 1,527,818 | 0.005247 | 6.2446 | 21.4002 ± 0.8032 | 0.002988 | 0.1259 |
| EfficientNet-B0 (Full) | 94.36 | 94.33 | 0.9959 | 4,019,782 | 0.030886 | 16.3770 | 132.1892 ± 4.1755 | 0.006045 | 0.0400 |
| ShuffleNetV2 (Full) | 93.69 | 93.66 | 0.9951 | 1,263,422 | 0.011087 | 5.2268 | 26.5987 ± 1.3823 | 0.003149 | 0.1234 |
| GreenNet Unstructured 30% | 91.26 | 91.24 | 0.9943 | 12,698 | 0.001003 | 0.0750 | 1.4628 ± 0.1487 | 0.000970 | 1.9261 |
| MobileNetV2 Unstructured 30% | 93.83 | 93.85 | 0.9966 | 2,236,106 | 0.023068 | 9.1886 | 34.3211 ± 1.3183 | 0.004121 | 0.0860 |
| TinyML ResNet-8 Unstructured 30% | 93.19 | 93.17 | 0.9963 | 204,058 | 0.024977 | 0.8362 | 2.1267 ± 0.1590 | 0.001461 | 0.6778 |
| GreenNet Structured 30% | 88.91 | 88.87 | 0.9910 | 6,533 | 0.000549 | 0.0485 | 1.4179 ± 0.0838 | 0.000970 | 2.1927 |
| MobileNetV2 Structured 30% | 92.89 | 92.92 | 0.9961 | 1,115,776 | 0.011771 | 4.6617 | 30.8562 ± 0.9673 | 0.004121 | 0.1106 |
| TinyML ResNet-8 Structured 30% | 92.15 | 92.13 | 0.9952 | 98,362 | 0.012098 | 0.4130 | 1.4973 ± 0.1179 | 0.001461 | 0.9531 |
| GreenNet Dynamic INT8 | 91.31 | 91.29 | 0.9943 | 12,698 | 0.001003 | 0.0730 | 1.6162 ± 0.1152 | 0.000970 | 1.8810 |
| MobileNetV2 Dynamic INT8 | 93.83 | 93.85 | 0.9966 | 2,236,106 | 0.023068 | 9.1466 | 56.0153 ± 2.6385 | 0.004121 | 0.0731 |
| TinyML ResNet-8 Dynamic INT8 | 92.77 | 92.75 | 0.9961 | 204,058 | 0.024977 | 0.8331 | 2.1652 ± 0.1667 | 0.001461 | 0.6716 |
| GreenNet Static PTQ INT8 | 90.91 | 90.88 | 0.9940 | 12,698 | 0.001003 | 0.0430 | 1.2320 ± 0.1465 | 0.000970 | 2.4453 |
| MobileNetV2 Static PTQ INT8 | 93.41 | 93.45 | 0.9961 | 2,236,106 | 0.023068 | 2.6487 | 7.2796 ± 0.4910 | 0.004121 | 0.2173 |
| TinyML ResNet-8 Static PTQ INT8 | 92.60 | 92.58 | 0.9960 | 204,058 | 0.024977 | 0.2336 | 1.5311 ± 0.1210 | 0.001461 | 1.1496 |

</details>

<details>
<summary><b>CIFAR-10 — 19 configurations</b></summary>

| Model | Acc. (%) | Precision (%) | ROC-AUC | Params | GMACs | Size (MB) | CPU ms (mean ± SD) | CO₂ (kg) | Green Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GreenNet | 86.03 | 86.08 | 0.9881 | 174,794 | 0.016641 | 0.7330 | 2.6735 ± 0.1927 | 0.003394 | 0.4575 |
| GreenNet + KD | 87.60 | 87.60 | 0.9909 | 174,794 | 0.016641 | 0.7330 | 2.6898 ± 0.1414 | 0.004604 | 0.4199 |
| TinyML ResNet-8 (Scratch) | 86.47 | 86.47 | 0.9892 | 204,526 | 0.033101 | 0.8381 | 2.8554 ± 0.7053 | 0.004054 | 0.4054 |
| MobileNetV2 (Full) | 92.33 | 92.35 | 0.9963 | 2,236,682 | 0.026055 | 9.1909 | 62.4781 ± 1.3925 | 0.005412 | 0.0633 |
| MobileNetV3-Small (Full) | 88.67 | 88.66 | 0.9926 | 1,528,106 | 0.005866 | 6.2457 | 17.4453 ± 0.7434 | 0.004154 | 0.1155 |
| EfficientNet-B0 (Full) | 93.27 | 93.26 | 0.9970 | 4,020,358 | 0.033979 | 16.3793 | 116.9209 ± 3.7648 | 0.007313 | 0.0387 |
| ShuffleNetV2 (Full) | 90.40 | 90.47 | 0.9943 | 1,263,854 | 0.012366 | 5.2286 | 23.2384 ± 0.7737 | 0.004362 | 0.1117 |
| GreenNet Unstructured 30% | 86.57 | 86.66 | 0.9892 | 174,794 | 0.016641 | 0.7330 | 2.6382 ± 0.1931 | 0.003394 | 0.4624 |
| MobileNetV2 Unstructured 30% | 92.33 | 92.35 | 0.9963 | 2,236,682 | 0.026055 | 9.1909 | 38.0983 ± 1.0730 | 0.005412 | 0.0746 |
| TinyML ResNet-8 Unstructured 30% | 86.92 | 87.05 | 0.9899 | 204,526 | 0.033101 | 0.8381 | 2.7046 ± 0.2396 | 0.004054 | 0.4150 |
| GreenNet Structured 30% | 83.61 | 83.63 | 0.9848 | 87,277 | 0.008677 | 0.3780 | 2.1641 ± 0.1364 | 0.003394 | 0.5949 |
| MobileNetV2 Structured 30% | 87.44 | 87.45 | 0.9905 | 1,116,172 | 0.013445 | 4.6633 | 30.2803 ± 1.0947 | 0.005412 | 0.0956 |
| TinyML ResNet-8 Structured 30% | 83.03 | 82.91 | 0.9836 | 98,686 | 0.016133 | 0.4143 | 1.6437 ± 0.0933 | 0.004054 | 0.5919 |
| GreenNet Dynamic INT8 | 86.03 | 86.09 | 0.9881 | 174,794 | 0.016641 | 0.7253 | 2.6610 ± 0.1476 | 0.003394 | 0.4598 |
| MobileNetV2 Dynamic INT8 | 92.31 | 92.33 | 0.9963 | 2,236,682 | 0.026055 | 9.1489 | 62.5868 ± 1.9711 | 0.005412 | 0.0633 |
| TinyML ResNet-8 Dynamic INT8 | 86.51 | 86.51 | 0.9892 | 204,526 | 0.033101 | 0.8349 | 2.6590 ± 0.1835 | 0.004054 | 0.4159 |
| GreenNet Static PTQ INT8 | 85.77 | 85.92 | 0.9879 | 174,794 | 0.016641 | 0.2268 | 1.6101 ± 0.1497 | 0.003394 | 0.7985 |
| MobileNetV2 Static PTQ INT8 | 91.71 | 91.76 | 0.9956 | 2,236,682 | 0.026055 | 2.6493 | 8.3503 ± 0.4554 | 0.005412 | 0.1861 |
| TinyML ResNet-8 Static PTQ INT8 | 86.35 | 86.34 | 0.9891 | 204,526 | 0.033101 | 0.2340 | 1.8606 ± 0.2339 | 0.004054 | 0.7145 |

</details>

## Controlled experiments and statistical evidence

### Validation-controlled five-seed grayscale comparison

Accuracy is mean ± sample standard deviation, in percentage points. Latency and emission entries are means across the five independent runs under the matched protocol.

| Dataset | Architecture | Test accuracy (%) | CPU latency (ms) | Target-task CO₂ (g) |
| --- | --- | ---: | ---: | ---: |
| MNIST | GreenNet | 98.892 ± 0.105 | 1.500 | 0.176 |
| MNIST | TinyML ResNet-8 | 99.460 ± 0.043 | 2.106 | 0.329 |
| MNIST | MobileNetV2 (pretrained backbone) | 99.508 ± 0.039 | 7.755 | 1.096 |
| Fashion-MNIST | GreenNet | 91.034 ± 0.270 | 1.529 | 0.641 |
| Fashion-MNIST | TinyML ResNet-8 | 92.942 ± 0.065 | 2.119 | 1.002 |
| Fashion-MNIST | MobileNetV2 (pretrained backbone) | 94.612 ± 0.185 | 7.644 | 3.287 |

GreenNet has lower mean classification accuracy than both comparators, but lower dense complexity, serialized size, host latency and estimated target-task emissions in this cohort. The four paired grayscale exact sign-flip tests all yield p = 0.0625; the Holm-adjusted paired t-tests are exploratory.

### Controlled CIFAR-10: parameter matching

| Architecture | Test accuracy (%) | Parameters | GMACs | Size (MB) | Estimated CO₂ (g) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GreenNet (scratch) | 85.858 ± 0.131 | 174,794 | 0.016641 | 0.733 | 4.906 |
| TinyML ResNet-8 (scratch, width-adjusted) | 86.100 ± 0.241 | 174,490 | 0.028294 | 0.718 | 5.249 |

Parameter mismatch: 0.174%. GreenNet uses 41.2% fewer dense GMACs and has 6.5% lower mean estimated training emissions, with a numerical accuracy deficit of 0.242 pp. The exact two-sided sign-flip p = 0.125 and exploratory paired t-test p = 0.179 do not establish a statistically significant difference. This is not evidence of equivalence. The paired percentile-bootstrap 95% interval [−0.536, −0.026] pp is exploratory given the five observations. Parameter matching does not imply identical compute, storage, or architectural design.

### Controlled CIFAR-10: pretrained initialization

| MobileNetV2 initialization | Test accuracy (%) | Parameters | GMACs | Estimated target-task CO₂ (g) |
| --- | ---: | ---: | ---: | ---: |
| Random initialization | 89.634 ± 0.132 | 2,236,682 | 0.026055 | 5.221 |
| ImageNet-1K V1 backbone | 91.090 ± 0.160 | 2,236,682 | 0.026055 | 5.219 |

Transferred backbone initialization improves mean accuracy by 1.456 pp under the matched protocol (exploratory paired t-test p = 0.000200; exact sign-flip p = 0.0625). Historical ImageNet pretraining emissions are excluded. The two controlled CIFAR-10 pairs were executed separately; cross-pair carbon comparisons are descriptive because monitoring boundaries differ.

### Original five-seed reference cohort (45 runs)

This separately retained cohort includes original test-selected reference results and should not be confused with the validation-controlled experiments above.

| Dataset | GreenNet accuracy (%) | TinyML ResNet-8 (%) | MobileNetV2 (%) |
| --- | ---: | ---: | ---: |
| MNIST | 99.120 ± 0.059 | 99.472 ± 0.041 | 99.492 ± 0.065 |
| Fashion-MNIST | 91.176 ± 0.216 | 92.904 ± 0.196 | 93.796 ± 0.078 |
| CIFAR-10 | 85.484 ± 0.346 | 86.530 ± 0.287 | 92.210 ± 0.098 |

<details>
<summary><b>Paired statistical results — GreenNet minus comparator</b></summary>

| Dataset | Comparator | Mean gap (pp) | Bootstrap 95% CI (pp) | Holm-adjusted paired t-test p | Signed Cohen's d_z | Exact sign-flip p |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| MNIST | MobileNetV2 | −0.372 | [−0.466, −0.306] | 0.002793 | −3.528 | 0.0625 |
| MNIST | TinyML ResNet-8 | −0.352 | [−0.400, −0.312] | 0.000646 | −6.156 | 0.0625 |
| Fashion-MNIST | MobileNetV2 | −2.620 | [−2.762, −2.468] | 0.0000370 | −13.396 | 0.0625 |
| Fashion-MNIST | TinyML ResNet-8 | −1.728 | [−2.006, −1.482] | 0.000929 | −5.213 | 0.0625 |
| CIFAR-10 | MobileNetV2 | −6.726 | [−6.894, −6.496] | 0.00000315 | −25.989 | 0.0625 |
| CIFAR-10 | TinyML ResNet-8 | −1.046 | [−1.420, −0.684] | 0.006992 | −2.280 | 0.0625 |

</details>

The six exploratory paired t-tests are Holm-adjusted within their own family. Negative effects favor the comparators in classification accuracy. All six exact two-sided sign-flip tests give p = 0.0625, the minimum attainable at five pairs under the sign-symmetry assumption; none meets the 0.05 threshold. Large standardized effects may reflect small paired variance. This analysis does not establish statistical superiority of the Green Score. The separate 54-test seed-42 per-sample McNemar family assesses paired prediction errors and is not independent seed-level evidence or evidence of different causal feature-learning mechanisms.

## Knowledge distillation

A frozen MobileNetV2 teacher transfers knowledge to GreenNet through a combination of hard-label classification loss and temperature-scaled soft-target loss with progressive alpha annealing. The validation grid covers temperatures {2, 4, 6, 8} and soft-loss weights {0.2, 0.4, 0.7, 0.9}; selected settings must be interpreted in the context of the recorded checkpoint-selection protocol.

| Dataset | FP32 accuracy (%) | KD accuracy (%) | Gain (pp) | FP32 CO₂ (g) | KD student CO₂ (g) | Teacher + KD (g) | FP32 / KD Green Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 99.12 | 99.22 | +0.10 | 0.281 | 0.610 | 1.978 | 3.1104 / 2.3538 |
| Fashion-MNIST | 91.33 | 91.45 | +0.12 | 0.970 | 1.936 | 6.057 | 1.8951 / 1.4653 |
| CIFAR-10 | 86.03 | 87.60 | +1.57 | 3.394 | 4.604 | 10.016 | 0.4575 / 0.4199 |

KD retains the student architecture, parameter count, and dense GMACs, but does not guarantee identical measured inference latency. Estimated student training and validation emissions increase by factors of approximately 2.17, 2.00, and 1.36. Its normalized Green Score decreases on all three datasets under the reference equal-weight policy. Teacher-inclusive figures add the teacher's target-task training estimate, excluding historical ImageNet pretraining.

## Pruning

### Mask-preserving global L1 unstructured pruning

The revised procedure preserves masks throughout recovery fine-tuning. Across six architectures, three datasets, and five target sparsity levels (10%, 20%, 30%, 40%, 50%), all 90 configurations achieve intended eligible-weight sparsity within rounding tolerance, with zero masked-weight regrowth.

| Dataset | GreenNet validation accuracy at 50% eligible sparsity | Masked weights | Whole-network sparsity | Regrown weights |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 98.90% | 5,944 | 46.81% | 0 |
| Fashion-MNIST | 92.92% | 5,944 | 46.81% | 0 |
| CIFAR-10 | 86.62% | 85,792 | 49.08% | 0 |

These are validation-ablation accuracies from a separate execution, not the seed-42 held-out table. The previously observed near-zero post-recovery sparsity resulted from premature mask removal and weight regrowth. It is not evidence of intrinsically nonredundant compact models. In the evaluated dense implementation, unstructured pruning does not reduce dense parameter count, GMACs or serialized size, and does not guarantee speedup without sparse storage and execution support.

### Dependency-aware structured channel pruning

| Dataset | Parameter reduction at 30% target | Validation accuracy loss (pp) | Parameters at 50% target | Size at 50% (MB) | Validation accuracy loss at 50% (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 48.55% | 0.64 | 3,794 | 0.0375 | 1.62 |
| Fashion-MNIST | 48.55% | 2.24 | 3,794 | 0.0375 | 6.94 |
| CIFAR-10 | 50.07% | 2.16 | 46,442 | 0.2132 | 5.46 |

Structured pruning changes tensor dimensions and can reduce dense computation and model storage. A target channel-pruning ratio is not the same as the percentage of total parameters removed. Accuracy degradation depends on the dataset and architecture. The 50% CIFAR-10 GreenNet accuracy loss is smaller than that observed for the four other architectures in the corresponding five-model structured ablation; this does not establish universal robustness.

## Quantization

Dynamic INT8 quantization applies to supported linear layers; convolution-heavy models therefore obtain relatively limited storage savings. Calibrated static PTQ uses 320 training examples (32 per class) and quantizes supported convolutional and linear modules on the PyTorch x86 CPU backend. Nine architecture–dataset static conversions were evaluated (GreenNet, TinyML ResNet-8, MobileNetV2 across three datasets). This is not a claim of fully integer-only MCU execution.

### GreenNet static PTQ — held-out benchmark

| Dataset | FP32 / PTQ accuracy (%) | Accuracy loss (pp) | FP32 / PTQ size (MB) | Size reduction | FP32 / PTQ mean CPU latency (ms) | Latency reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 99.12 / 99.07 | 0.05 | 0.0750 / 0.0430 | 42.6% | 1.5335 / 1.2425 | 19.0% |
| Fashion-MNIST | 91.33 / 90.91 | 0.42 | 0.0750 / 0.0430 | 42.6% | 1.5393 / 1.2320 | 20.0% |
| CIFAR-10 | 86.03 / 85.77 | 0.26 | 0.7330 / 0.2268 | 69.1% | 2.6735 / 1.6101 | 39.8% |

GreenNet static PTQ achieves the highest reported normalized Green Score among the 19 configurations in each of these three benchmark tables: 4.0134, 2.4453 and 0.7985. These scores retain the original training-emission boundary and exclude additional quantization-conversion emissions.

## Green Score and sustainability analysis

### Dimensionless multicriteria index

The revised Green Score uses fixed reference quantities and explicit preferences:

$$
G_{\gamma,\mathbf{w}} =
\frac{(A/A_{\mathrm{ref}})^{\gamma}}
{(E/E_{\mathrm{ref}})^{w_E}(S/S_{\mathrm{ref}})^{w_S}(L/L_{\mathrm{ref}})^{w_L}},
\qquad w_E+w_S+w_L=1.
$$

| Symbol | Meaning | Reference |
| --- | --- | ---: |
| A | Classification accuracy (fraction, not percentage) | 1 |
| E | Estimated target-task training and validation CO₂ | 0.001 kg |
| S | Serialized model size | 1 MB |
| L | Mean host-CPU inference latency | 1 ms |
| γ | Accuracy preference exponent | 1 (default) |
| w_E, w_S, w_L | Nonnegative cost weights | 1/3 each (default) |

At equal weights, scaling all three cost terms by a positive factor λ scales the score by λ⁻¹; scaling only one cost scales it by λ⁻¹/³. The score is a preference-dependent decision index combining one-time training estimates and per-inference timing, not a measured lifecycle-carbon quantity. A higher score does not necessarily mean a model Pareto-dominates another.

### Equal-weight scores (revised seed-42 benchmark)

| Dataset | GreenNet FP32 | TinyML ResNet-8 | MobileNetV2 | GreenNet / MobileNetV2 | GreenNet static PTQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 3.1104 | 1.0711 | 0.2127 | 14.6× | 4.0134 |
| Fashion-MNIST | 1.8951 | 0.6632 | 0.0727 | 26.1× | 2.4453 |
| CIFAR-10 | 0.4575 | 0.4054 | 0.0633 | 7.2× | 0.7985 |

These are normalized scores, not the former unit-dependent index. For comparison, the separate validation-controlled grayscale cohort reports scores of 3.6577 / 1.1933 / 0.2328 on MNIST and 2.1743 / 0.7678 / 0.1542 on Fashion-MNIST (GreenNet / TinyML / MobileNetV2). Scores from different executions must not be pooled.

### Preference sensitivity

For the three original architectures (GreenNet, TinyML ResNet-8, MobileNetV2), 66 nonnegative cost-weight triples on a 0.1 simplex are crossed with five accuracy exponents, yielding 330 deterministic scenarios per dataset.

| Grid and cohort | MNIST (GreenNet first) | Fashion-MNIST | CIFAR-10 |
| --- | ---: | ---: | ---: |
| Revised seed-42, γ = {0.5, 1, 2, 3, 5} | 330/330 | 330/330 | 330/330 |
| Revised seed-42, γ = {1, 2, 4, 8, 16} | 330/330 | 330/330 | 318/330 |
| Validation-controlled five-seed grayscale, γ = {1, 2, 4, 8, 16} | 330/330 | 329/330 | Not evaluated in this cohort |

The extended seed-42 CIFAR-10 grid also favors TinyML ResNet-8 in four scenarios and MobileNetV2 in eight. The revised seed-42 counts are reproducible from the rounded benchmark inputs using the formula above. Scenario counts are not statistical probabilities, uncertainty intervals, or a guarantee of superiority under every sustainability preference.

### Accuracy-constrained selection

Highest equal-weight Green Score among GreenNet, TinyML ResNet-8, and MobileNetV2, subject to an allowable accuracy loss from the best of these three seed-42 architectures:

| Allowed loss (pp) | MNIST | Fashion-MNIST | CIFAR-10 |
| ---: | --- | --- | --- |
| 0.5 | GreenNet | MobileNetV2 | MobileNetV2 |
| 1 | GreenNet | MobileNetV2 | MobileNetV2 |
| 2 | GreenNet | TinyML ResNet-8 | MobileNetV2 |
| 5 | GreenNet | GreenNet | MobileNetV2 |
| 7 | GreenNet | GreenNet | GreenNet |

The accuracy–carbon Pareto analysis compares non-dominated configurations rather than ranking by a single index. GreenNet represents a low-emission trade-off among the four plotted configurations; the preferred model depends on acceptable accuracy and resource cost. Descriptive correlations with inverse parameter count and inverse GMACs are used as external structural checks, not as independent inferential validation of the index. Correlations with the index's own cost components are not treated as independent evidence.

## Carbon accounting

CodeCarbon estimates host-side target-task training and validation emissions using power information and carbon-intensity assumptions, with a five-second monitoring interval. These estimates are not physical power-meter readings or full lifecycle inventories.

### Reference training emissions

| Dataset | GreenNet (g) | MobileNetV2 (g) | Reduction |
| --- | ---: | ---: | ---: |
| MNIST | 0.281 | 1.368 | 79.4% |
| Fashion-MNIST | 0.970 | 4.121 | 76.5% |
| CIFAR-10 | 3.394 | 5.412 | 37.3% |

### Incremental compression costs

Recovery fine-tuning after 30% pruning in a separately recorded main-benchmark execution (grams of estimated CO₂):

| Dataset | GreenNet unstructured | GreenNet structured | MobileNetV2 unstructured | MobileNetV2 structured |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 0.222 | 0.202 | 1.074 | 0.842 |
| Fashion-MNIST | 0.465 | 0.421 | 2.237 | 1.679 |
| CIFAR-10 | 1.920 | 1.784 | 3.233 | 3.032 |

Short pruning and quantization-conversion operations may fall below CodeCarbon's five-second monitoring resolution; unresolved emissions are not zero. The separately recorded stage estimates, validation-ablation costs, and KD estimates are not summed across unrelated executions as if they represent one measured lifecycle.

### Hypothetical historical pretraining allocation

The study addresses inherited ImageNet pretraining cost through illustrative GPU-only scenarios of 12, 64, and 240 kg CO₂ per checkpoint and assumed reuse counts of 1,000, 10,000, 100,000, and 1,000,000 downstream training applications.

$$C_{\mathrm{allocated}}=C_{\mathrm{target}}+\frac{C_{\mathrm{pretrain}}}{N}$$

The four pretrained checkpoints each receive independently varied historical cost assumptions: 3⁴ × 4 = 324 deterministic scenarios per dataset. Under the reference 64-kg assumption and 100,000 reuses, the hypothetical allocation is 0.640 g per downstream application. The main analysis reports GreenNet first under unconstrained equal-weight selection among six original architectures across these scenarios. Accuracy constraints can nevertheless exclude GreenNet. These are hypothetical allocation scenarios, not measured historical emissions or guaranteed bounds; facility and non-GPU overheads are excluded.

## Host-CPU profiling and edge resource screening

The following additional Kaggle profiling execution covers 21 model configurations. Latency is mean ± standard deviation of 100 timed single-image CPU forward passes. The file screen indicates whether the reported serialized model size is below the notebook's 1 MB threshold. It does **not** measure MCU SRAM, flash compatibility, runtime allocations, or physical-device performance. These results are separate from the main benchmark timing values and are not substituted into its Green Scores.

| Dataset | Configuration | CPU latency (ms) | Size (MB) | <1 MB file screen |
| --- | ---: | ---: | ---: | ---: |
| MNIST | GreenNet FP32 | 1.433 ± 0.160 | 0.0742 | Yes |
| MNIST | GreenNet dynamic INT8 | 1.595 ± 0.148 | 0.0730 | Yes |
| MNIST | GreenNet static PTQ | 1.291 ± 0.140 | 0.0430 | Yes |
| MNIST | TinyML ResNet-8 FP32 | 2.091 ± 0.302 | 0.8355 | Yes |
| MNIST | TinyML ResNet-8 static PTQ | 1.559 ± 0.229 | 0.2336 | Yes |
| MNIST | MobileNetV2 dynamic INT8 | 8.651 ± 0.666 | 9.1466 | No |
| MNIST | MobileNetV2 static PTQ | 5.787 ± 0.347 | 2.6487 | No |
| Fashion-MNIST | GreenNet FP32 | 1.511 ± 0.180 | 0.0742 | Yes |
| Fashion-MNIST | GreenNet dynamic INT8 | 1.607 ± 0.121 | 0.0730 | Yes |
| Fashion-MNIST | GreenNet static PTQ | 1.186 ± 0.112 | 0.0430 | Yes |
| Fashion-MNIST | TinyML ResNet-8 FP32 | 2.475 ± 0.626 | 0.8355 | Yes |
| Fashion-MNIST | TinyML ResNet-8 static PTQ | 1.516 ± 0.126 | 0.2336 | Yes |
| Fashion-MNIST | MobileNetV2 dynamic INT8 | 57.944 ± 2.307 | 9.1466 | No |
| Fashion-MNIST | MobileNetV2 static PTQ | 7.549 ± 0.535 | 2.6487 | No |
| CIFAR-10 | GreenNet FP32 | 2.741 ± 0.187 | 0.7321 | Yes |
| CIFAR-10 | GreenNet dynamic INT8 | 3.109 ± 0.581 | 0.7253 | Yes |
| CIFAR-10 | GreenNet static PTQ | 1.788 ± 0.204 | 0.2268 | Yes |
| CIFAR-10 | TinyML ResNet-8 FP32 | 2.696 ± 0.157 | 0.8373 | Yes |
| CIFAR-10 | TinyML ResNet-8 static PTQ | 1.902 ± 0.240 | 0.2340 | Yes |
| CIFAR-10 | MobileNetV2 dynamic INT8 | 61.961 ± 1.589 | 9.1489 | No |
| CIFAR-10 | MobileNetV2 static PTQ | 8.621 ± 1.246 | 2.6493 | No |

In this additional execution, GreenNet static PTQ has the lowest **observed mean** host latency and smallest model file in each dataset among the listed configurations. All GreenNet variants remain below 0.8 MB; CIFAR-10 dynamic INT8 has a mean latency of 3.109 ms, so not every GreenNet variant is below 3 ms. No target-hardware throughput inference follows from these timings.

A separate earlier host-memory profiling execution reported GreenNet's largest observed leaf-layer output as 49 KiB for the grayscale tasks and 256 KiB for CIFAR-10. Sampled process RSS of approximately 2942.1–2942.4 MiB includes the Python/PyTorch process, and neither quantity measures peak simultaneous live activation memory or MCU tensor-arena size. The earlier execution used Intel Xeon 2.00 GHz (2 physical/4 logical cores), Linux, PyTorch 2.11.0+cu130, one inference thread, batch size one, 10 warm-ups and 100 timed passes. These environment details apply only to that earlier profiling execution, not automatically to the 21-configuration execution above.

## Explainability and dashboard

The manuscript investigates feature localization with Grad-CAM at `stage4.dsblock.pw`, the final pointwise convolution before global average pooling. The visualizations provide qualitative evidence of salient regions in representative test examples; they do not prove causal reasoning, class-wide robustness, or that all predictions are free of spurious cues.

A Streamlit demonstration [Video)](https://youtu.be/oKFG2GStpWY) described in the manuscript supports dataset selection, predicted class, confidence, softmax probabilities, Grad-CAM heatmaps, and sustainability comparisons. Dashboard timings and memory-related indicators are host-specific. The demonstration is not an embedded-device benchmark. No public live-demo URL is asserted here.

### Reproduction workflow

1. Prepare the official MNIST, Fashion-MNIST or CIFAR-10 data and record the training/validation partition, seed and dataset-specific preprocessing.
2. Train the reference architecture or matched controlled comparison under the recorded optimizer, scheduler, augmentation, batch size and epoch budget.
3. Select checkpoints using validation accuracy only for revised held-out experiments; keep official test data separate from configuration selection.
4. Run KD, pruning or quantization experiments using the relevant validation-selected checkpoints. Preserve pruning masks through recovery; calibrate static PTQ with training images only.
5. Record test accuracy, precision, ROC-AUC, dense parameters/GMACs, serialized state size, and host-CPU latency. Log hardware, software, thread settings, timing protocol and backend for each execution.
6. Record CodeCarbon emissions by training and compression stage; retain missing/unresolved estimates as such. Compute normalized scores and sensitivity analyses using the corresponding cohort's inputs.
7. For paired statistical tests, retain per-seed observations and prediction pairs, report signed effects and uncertainty, and specify each multiple-testing family.

The reference benchmark latency protocol is CPU-only, batch size one, one inference thread, 10 warm-up passes and 100 timed forward passes. The additional 21-configuration profile is documented above using its supplied measurement count. Exact environment manifests and revised run logs are needed to reproduce the latter execution. Software versions should be taken from the corresponding run manifests, not assumed identical across Kaggle sessions.

Relevant software includes Python, PyTorch/TorchVision, CodeCarbon, ptflops, NumPy, and the Streamlit dashboard stack. A verified dependency lockfile, exact supplementary notebook paths, and checkpoint download URLs are not asserted here.

## Limitations

- Original architecture-specific benchmark recipes differ; matched controls reduce particular confounders but do not isolate every architecture and training factor.
- CodeCarbon estimates depend on hardware power and carbon-intensity assumptions; inherited pretraining and compression costs are reported under explicit accounting boundaries.
- No physical MCU deployment, peak MCU SRAM measurement, target-runtime operator validation, or direct embedded-device energy measurement has been performed.

Future research includes larger and domain-specific benchmarks, more independent training seeds, quantization-aware training, preference-aware architecture search, and physical edge-device runtime, memory and energy validation.

## Author and contact

**Abrar Hossain Zahin**  
Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh  

<div align="center">
<a href="https://www.linkedin.com/in/md-abrar-hossain-zahin-3160272a4/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
<a href="https://github.com/Zahin2470"><img src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub"/></a>
<a href="https://www.kaggle.com/code/mdabrarhossainzahin/greennet-cnn-green-computing"><img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle"/></a>
<a href="https://www.researchgate.net/profile/Abrar-Zahin-7"><img src="https://img.shields.io/badge/ResearchGate-00CCBB?style=flat-square&logo=researchgate&logoColor=white" alt="ResearchGate"/></a>
<a href="https://scholar.google.com/citations?user=PggflFIAAAAJ"><img src="https://img.shields.io/badge/Google%20Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white" alt="Google Scholar"/></a>
</div>

### Citation and research status

If you use GreenNet in your research, please cite the manuscript titled **GreenNet: A Memory-Efficient Depthwise Separable Residual Architecture and a Multicriteria Evaluation Framework for Sustainable Edge AI**. The final bibliographic record, DOI, publication status, author list, and citation details should follow the accepted manuscript when available. No publication acceptance or official benchmark certification is implied by this README.

---

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0d9488,34d399&height=110&section=footer&text=Sustainable%20AI%20%C2%B7%20East%20West%20University&fontSize=17&fontColor=ffffff&fontAlignY=72" width="100%" alt="Sustainable AI — East West University"/>
<sub>© 2025–2026 Abrar Hossain Zahin · GreenNet Research Project</sub>
</div>
