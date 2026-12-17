<div align="center">
  <img
    src="https://capsule-render.vercel.app/api?type=waving&color=0:0D9488,100:34D399&height=220&section=header&text=%F0%9F%8C%BF%20GreenNet&fontSize=62&fontColor=FFFFFF&fontAlignY=38&desc=Compact%20CNN%20for%20Sustainable%20AI&descAlignY=62"
    width="100%"
    alt="🌿 GreenNet — Compact CNN for Sustainable AI"/>

  <h2>GreenNet: Accuracy–Resource Trade-offs Between Compact CNN Design and Post-Hoc Compression for Sustainable AI</h2>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/CodeCarbon-Emission%20Estimates-2ea043?style=flat-square" alt="CodeCarbon estimates"/>
  <img src="https://img.shields.io/badge/Benchmarks-3-0d9488?style=flat-square" alt="Three benchmarks"/>
  <img src="https://img.shields.io/badge/Statistical%20cohort-5%20seeds-64748b?style=flat-square" alt="Five-seed cohort"/>
</div>

---

## Overview

GreenNet is a compact, from-scratch convolutional neural network (CNN) built with depthwise-separable residual blocks. This research examines the accuracy–resource trade-offs of compact architectural design against pretrained CNNs, post-hoc compression methods, and a task-adapted from-scratch TinyML-oriented comparator.

The evaluation covers classification accuracy, parameter count, serialized model size, dense multiply–accumulate operations (GMACs), host-CPU inference latency, CodeCarbon-estimated target-task training and validation emissions, and a dimensionless multicriteria Green Score. Additional experiments investigate knowledge distillation (KD), mask-preserving unstructured pruning, dependency-aware structured channel pruning, dynamic INT8 quantization, and calibrated static post-training quantization (PTQ).

**Important scope:** all deployment-oriented measurements in this repository are host-side measurements or file-size/memory proxies. No physical microcontroller (MCU) deployment, target-device SRAM validation, or embedded-device energy measurement is claimed.

## Experimental versions and evidence policy

Two generations of GreenNet experiments are preserved in this research project. They should be treated as separate experimental records, not pooled into a single dataset.

| Evidence generation | Description | How to interpret it |
| --- | --- | --- |
| **Original submission snapshot** | The benchmark results and experimental outputs associated with the initially submitted manuscript. | Retain as a historical record of the submitted study. Do not silently replace its numbers or mix its metrics with the revised experiments. |
| **Revised local-GPU experiments** | Additional validation-selected experiments, five-seed comparisons, controlled architecture/initialization studies, mask-preserving pruning, revised quantization and carbon analyses, and separate host profiling. | Use the corresponding revised tables and cohort descriptions when discussing the revised manuscript. Each execution retains its own protocol and measurement boundary. |

The revised evidence distinguishes the primary validation-selected benchmark, the 45-run five-seed cohort, the separate five-seed grayscale control, the CIFAR-10 controls, pruning ablations, quantization runs, and host profiling executions. Legacy test-selected experiments are not presented as leakage-controlled held-out estimates. Results from independent runs are not averaged or combined unless the associated analysis explicitly defines that operation.

<details>
<summary><b>Original submission snapshot — historical reference only</b></summary>

The earlier submitted benchmark reported the following GreenNet headline values. They are retained here for traceability and should not be mixed with the revised benchmark below. The earlier results are valid as records of that submission-era execution; where checkpoint selection used the official test set, they are not leakage-controlled held-out estimates. The checkpoint-selection protocol and carbon/Green Score accounting differ from the revised primary evidence.

| Dataset | Earlier GreenNet accuracy (%) | Earlier serialized size (MB) | Earlier estimated CO₂e (g) | Earlier Green Score |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 99.12 | 0.0750 | 0.281 | 3.1104 |
| Fashion-MNIST | 91.33 | 0.0750 | 0.970 | 1.8951 |
| CIFAR-10 | 86.03 | 0.7330 | 3.394 | 0.4575 |

These historical values document the earlier submitted result set; they are not the revised headline results and are not pooled with the revised local-GPU experiments. Green Score and emissions values should not be compared across the two generations without accounting for their changed measurement and normalization boundaries.

</details>

## Highlights

<div align="center">
<table>
<tr>
<td align="center" width="25%"><h2>123.9×</h2><b>Maximum storage ratio</b><br/><sub>MobileNetV2 / GreenNet, revised benchmark</sub></td>
<td align="center" width="25%"><h2>68.9%</h2><b>Lower estimated CO₂e</b><br/><sub>Maximum target-task reduction vs MobileNetV2</sub></td>
<td align="center" width="25%"><h2>41.2%</h2><b>Fewer dense GMACs</b><br/><sub>Separate parameter-matched CIFAR-10 control</sub></td>
<td align="center" width="25%"><h2>69.1%</h2><b>PTQ storage reduction</b><br/><sub>CIFAR-10, revised benchmark</sub></td>
</tr>
</table>
</div>

- **12,698–174,794 parameters** and approximately **0.074–0.732 MB** of serialized FP32 model storage in the revised seed-42 benchmark.
- **99.12%, 91.22%, and 85.37%** held-out test accuracy on MNIST, Fashion-MNIST, and CIFAR-10 in the revised main benchmark.
- GreenNet uses up to **123.9× less serialized storage** than MobileNetV2 and reduces the reported target-task training–validation emissions by **27.4%–68.9%**, depending on the dataset.
- Static PTQ reduces GreenNet's serialized storage by **42.3%, 42.3%, and 69.1%** on MNIST, Fashion-MNIST, and CIFAR-10, respectively; its host-CPU latency effect is dataset-dependent.
- A separate parameter-matched CIFAR-10 experiment reports **41.2% fewer dense GMACs** for GreenNet, with a numerical accuracy deficit of **0.242 percentage points** against the matched scratch ResNet-8.

## Research contributions

| Component | Contribution |
| --- | --- |
| Compact architecture | Depthwise-separable residual CNN trained from scratch, with dataset-specific capacity. |
| Benchmarking | GreenNet, a task-adapted scratch TinyML ResNet-8, and four pretrained CNN baselines. |
| Controlled comparisons | Five-seed grayscale evaluation, parameter-matched CIFAR-10 comparison, and MobileNetV2 initialization control. |
| Knowledge distillation | Frozen MobileNetV2 teacher, validation-based temperature/soft-loss ablation, and explicit accuracy–emission accounting. |
| Pruning | Global L1 masks retained during recovery and dependency-aware structured channel pruning. |
| Quantization | Supported-layer dynamic INT8 and calibrated static PTQ of supported convolutional and linear modules. |
| Sustainability assessment | Normalized Green Score, preference sensitivity, accuracy-constrained selection, Pareto analysis, and hypothetical pretraining-carbon allocation. |
| Statistical analysis | Five-seed paired comparisons, bootstrap intervals, signed paired effects, Holm adjustment, exact sign-flip tests, and seed-42 McNemar comparisons. |
| Explainability | Qualitative Grad-CAM feature-localization analysis. |
| Deployment-oriented assessment | Host-CPU profiling and serialized file-size/host-memory screening, with explicit hardware-validation limitations. |

## Datasets and architecture

| Dataset | Input type | Classes | Official train / test | GreenNet parameters | FP32 size (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) | Grayscale digits | 10 | 60,000 / 10,000 | 12,698 | 0.074153 |
| [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) | Grayscale apparel | 10 | 60,000 / 10,000 | 12,698 | 0.074153 |
| [CIFAR-10](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python) | RGB objects | 10 | 50,000 / 10,000 | 174,794 | 0.732137 |

GreenNet uses depthwise-separable residual blocks, global average pooling, and a task-specific classifier. The grayscale configurations use a base channel setting of 16, while the CIFAR-10 configuration uses 64. The competing architectures are a task-adapted TinyML ResNet-8 trained from scratch, MobileNetV2, MobileNetV3-Small, EfficientNet-B0, and ShuffleNetV2. The TinyML comparator is MLPerf Tiny-inspired; it is **not** an official MLPerf Tiny benchmark submission.

## Revised benchmark results

The following table summarizes the revised main seed-42 benchmark used in the Results and Analysis section. These single-run results are distinct from the five-seed means and the additional controlled cohorts below.

### Accuracy and resource comparison

| Dataset | Model | Accuracy (%) | Parameters | Dense GMACs | Size (MB) | Target-task CO₂e (g) | Green Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | GreenNet | 99.12 | 12,698 | 0.001003 | 0.074153 | 3.569 | 1.2863 |
|  | GreenNet + KD | 99.19 | 12,698 | 0.001003 | 0.074153 | 3.917 | 1.2246 |
|  | TinyML ResNet-8 (scratch) | 99.50 | 204,058 | 0.024977 | 0.835454 | 3.838 | 0.4609 |
|  | MobileNetV2 | 99.58 | 2,236,106 | 0.023068 | 9.184139 | 10.457 | 0.0801 |
| Fashion-MNIST | GreenNet | 91.22 | 12,698 | 0.001003 | 0.074153 | 9.958 | 0.8235 |
|  | GreenNet + KD | 91.58 | 12,698 | 0.001003 | 0.074153 | 14.917 | 0.7198 |
|  | TinyML ResNet-8 (scratch) | 92.99 | 204,058 | 0.024977 | 0.835454 | 13.162 | 0.2873 |
|  | MobileNetV2 | 94.19 | 2,236,106 | 0.023068 | 9.184139 | 32.066 | 0.0201 |
| CIFAR-10 | GreenNet | 85.37 | 174,794 | 0.016641 | 0.732137 | 38.346 | 0.1932 |
|  | GreenNet + KD | 86.22 | 174,794 | 0.016641 | 0.732137 | 36.646 | 0.2001 |
|  | TinyML ResNet-8 (scratch) | 86.35 | 204,526 | 0.033101 | 0.837310 | 27.263 | 0.1998 |
|  | MobileNetV2 | 92.49 | 2,236,682 | 0.026055 | 9.186443 | 52.877 | 0.0155 |

The reported emissions are CodeCarbon-estimated target-task training and validation costs under the stated accounting boundaries. Historical ImageNet pretraining, embedded-device inference, and unresolved short-duration compression events are not included in these benchmark values. Green Score values are conditional on the fixed reference quantities, weights, and accounting boundaries defined below.

### Relative comparison with MobileNetV2

| Dataset | GreenNet accuracy deficit (pp) | Storage ratio (MobileNetV2 / GreenNet) | Lower target-task CO₂e |
| --- | ---: | ---: | ---: |
| MNIST | 0.46 | 123.9× | 65.9% |
| Fashion-MNIST | 2.97 | 123.9× | 68.9% |
| CIFAR-10 | 7.12 | 12.5× | 27.4% |

### Additional architecture references

The revised benchmark also includes MobileNetV3-Small, EfficientNet-B0, and ShuffleNetV2. Their full per-configuration values remain in the manuscript's 19-configuration tables. This README emphasizes the principal GreenNet, TinyML ResNet-8, and MobileNetV2 comparisons to keep the repository overview concise and to avoid duplicating every manuscript table.

## Experimental cohorts and protocols

The revised experiments use separate cohorts because their model-selection rules, optimization recipes, and measurement boundaries differ.

| Cohort | Scope | Interpretation |
| --- | --- | --- |
| Revised seed-42 benchmark | 19 configurations × 3 datasets | Main single-run benchmark tables, KD, selected compression, and Green Score inputs. |
| Primary five-seed cohort | 3 architectures × 3 datasets × 5 seeds = 45 model–seed results | Validation-selected paired accuracy analysis; not pooled with separate controls. |
| Validation-controlled grayscale (V5) | 3 architectures × 2 datasets × 5 seeds = 30 runs | Fixed class-stratified split, matched optimization, and held-out test evaluation. |
| CIFAR-10 parameter-matched control | GreenNet vs width-adjusted scratch TinyML ResNet-8, 5 seeds | Near-matched parameter count and matched training protocol for this pair. |
| CIFAR-10 initialization control | MobileNetV2 scratch vs ImageNet-1K V1 backbone, 5 seeds | Separate controlled comparison of initialization. |
| Pruning ablations | Separate validation-based and seed-42 executions | Accuracy, mask integrity, regrowth, structural parameter reduction, and recovery cost. |
| Quantization | Dynamic and calibrated static PTQ executions | Supported-operator conversion and host-side accuracy/storage/latency measurements. |
| Host profiling and memory screening | Separate execution-specific records | Host-only measurements; values are not pooled with Green Score inputs unless explicitly stated. |

The primary five-seed statistical cohort uses seeds `42, 123, 246, 456, 1024`. The grayscale V5 and CIFAR-10 controls are separate cohorts. The official test partition is used for final evaluation in the validation-controlled experiments; configuration selection and calibration use training/validation data as specified by each protocol. Earlier test-selected records are retained only as historical evidence and are not represented as leakage-controlled estimates.

### Primary five-seed paired accuracy evidence

The five-seed paired differences below are GreenNet minus the comparator, in percentage points. Negative values indicate lower GreenNet accuracy. Exact two-sided sign-flip tests have a minimum attainable value of 0.0625 for five pairs and are interpreted as exploratory.

| Dataset | Comparator | Mean paired difference (pp) | Bootstrap 95% CI (pp) | Exact sign-flip p |
| --- | --- | ---: | --- | ---: |
| MNIST | MobileNetV2 | −0.372 | [−0.466, −0.306] | 0.0625 |
| MNIST | TinyML ResNet-8 | −0.352 | [−0.400, −0.312] | 0.0625 |
| Fashion-MNIST | MobileNetV2 | −2.620 | [−2.762, −2.468] | 0.0625 |
| Fashion-MNIST | TinyML ResNet-8 | −1.728 | [−2.006, −1.482] | 0.0625 |
| CIFAR-10 | MobileNetV2 | −6.726 | [−6.894, −6.496] | 0.0625 |
| CIFAR-10 | TinyML ResNet-8 | −1.046 | [−1.420, −0.684] | 0.0625 |

The associated paired *t*-tests, effect sizes, and Holm-adjusted values are reported in the manuscript and Supplementary Material. Parametric results are exploratory with five paired observations; the exact tests do not reach the 0.05 threshold. The five seeds share the same dataset partition and official test set, so this analysis measures training-seed variability rather than independent dataset-split variability.

### Validation-controlled five-seed grayscale comparison

| Dataset | Architecture | Test accuracy (%) | CPU latency (ms) | Target-task CO₂e (g) |
| --- | --- | ---: | ---: | ---: |
| MNIST | GreenNet | 98.892 ± 0.105 | 1.500 | 0.176 |
| MNIST | TinyML ResNet-8 | 99.460 ± 0.043 | 2.106 | 0.329 |
| MNIST | MobileNetV2 (pretrained backbone) | 99.508 ± 0.039 | 7.755 | 1.096 |
| Fashion-MNIST | GreenNet | 91.034 ± 0.270 | 1.529 | 0.641 |
| Fashion-MNIST | TinyML ResNet-8 | 92.942 ± 0.065 | 2.119 | 1.002 |
| Fashion-MNIST | MobileNetV2 (pretrained backbone) | 94.612 ± 0.185 | 7.644 | 3.287 |

This separate V5 cohort uses a fixed class-stratified 55,000/5,000 training/validation split for each grayscale dataset and five matched seeds. GreenNet has lower mean accuracy than both comparators, but lower parameter count, dense GMACs, host-CPU latency, and estimated target-task emissions under this protocol. These observations do not imply accuracy equivalence or superiority.

### Controlled CIFAR-10: parameter-matched comparison

| Architecture | Test accuracy (%) | Parameters | Dense GMACs | Size (MB) | Estimated target-task CO₂e (g) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GreenNet (scratch) | 85.858 ± 0.131 | 174,794 | 0.016641 | 0.733 | 4.906 |
| TinyML ResNet-8 (scratch, width-adjusted) | 86.100 ± 0.241 | 174,490 | 0.028294 | 0.718 | 5.249 |

The parameter mismatch is 0.174%. GreenNet uses 41.2% fewer dense GMACs and has 6.5% lower mean estimated training emissions, with a numerical accuracy deficit of 0.242 pp. The exact two-sided sign-flip test gives `p = 0.125`; the exploratory paired *t*-test gives `p = 0.179`. These results do not establish statistical equivalence.

### Controlled CIFAR-10: pretrained initialization

| MobileNetV2 initialization | Test accuracy (%) | Parameters | Dense GMACs | Estimated target-task CO₂e (g) |
| --- | ---: | ---: | ---: | ---: |
| Random initialization | 89.634 ± 0.132 | 2,236,682 | 0.026055 | 5.221 |
| ImageNet-1K V1 backbone | 91.090 ± 0.160 | 2,236,682 | 0.026055 | 5.219 |

Transferred backbone initialization improves mean accuracy by 1.456 pp under the matched protocol. The exploratory paired *t*-test gives `p = 0.000200`, while the exact two-sided sign-flip test gives `p = 0.0625`. Historical ImageNet pretraining emissions are excluded from the target-task figures.

## Knowledge distillation

A frozen MobileNetV2 teacher transfers knowledge to GreenNet using hard-label classification loss and temperature-scaled soft-target loss with progressive soft-loss weighting. The validation grid evaluates temperatures `{2, 4, 6, 8}` and soft-loss weights `{0.2, 0.4, 0.7, 0.9}`.

| Dataset | FP32 accuracy (%) | KD accuracy (%) | Accuracy gain (pp) | Student-only normalized fit-emission change |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 99.12 | 99.19 | +0.07 | +9.8% |
| Fashion-MNIST | 91.22 | 91.58 | +0.36 | +49.8% |
| CIFAR-10 | 85.37 | 86.22 | +0.85 | −4.4% |

KD retains the student's parameter count and dense GMACs. In the revised main seed-42 accounting, student-only normalized fit emissions change by +9.8%, +49.8%, and −4.4% across the three datasets; the Green Score decreases on the grayscale tasks and increases slightly on CIFAR-10. A conditional newly trained teacher increases the teacher-inclusive cost relative to standalone GreenNet. Separate supplementary KD/teacher accounting records use their own execution and monitoring boundary and are not pooled with these main-benchmark estimates; historical ImageNet pretraining is excluded.

## Pruning

### Mask-preserving global L1 unstructured pruning

The revised procedure retains binary masks throughout recovery fine-tuning and materializes the pruned tensors after recovery. The separate 30% mask-preserving deployment comparison reports the following held-out results:

| Dataset | Architecture | Original accuracy (%) | Unstructured 30% accuracy (%) | Eligible sparsity | Masked-weight regrowth |
| --- | --- | ---: | ---: | ---: | ---: |
| MNIST | GreenNet | 99.12 | 99.13 | 30% | 0 |
| MNIST | MobileNetV2 | 99.43 | 99.45 | 30% | 0 |
| Fashion-MNIST | GreenNet | 91.33 | 91.41 | 30% | 0 |
| Fashion-MNIST | MobileNetV2 | 93.83 | 93.83 | 30% | 0 |
| CIFAR-10 | GreenNet | 86.03 | 86.51 | 30% | 0 |
| CIFAR-10 | MobileNetV2 | 92.33 | 92.33 | 30% | 0 |

A separate validation-based sparsity ablation achieved the specified eligible-weight sparsity at 30% and 50% targets with zero recorded masked-weight regrowth. Whole-network sparsity is lower than eligible-weight sparsity because not all parameters are eligible for pruning. At 50% eligible sparsity, GreenNet's whole-network zero fractions are 46.81% on the grayscale models and 49.08% on CIFAR-10. The 50% accuracy values from earlier test-selected experiments are not treated as revised held-out results.

In the evaluated dense implementation, unstructured pruning does not reduce dense parameter counts, dense GMACs, or serialized tensor dimensions. It does not guarantee acceleration without sparse-aware storage and execution support.

### Dependency-aware structured channel pruning

Structured pruning removes channels and changes tensor dimensions, reducing dense parameter count and GMACs. A target channel-pruning percentage is not the same as the percentage of total parameters removed.

| Dataset | GreenNet parameters at 50% target | Approx. size (MB) | Validation accuracy at 50% target (%) |
| --- | ---: | ---: | ---: |
| MNIST | 3,794 | 0.0375 | 97.06 |
| Fashion-MNIST | 3,794 | 0.0375 | 87.94 |
| CIFAR-10 | 46,442 | 0.2132 | 82.36 |

Accuracy degradation depends on dataset and architecture. These serialized-size reductions are preliminary storage indicators, not verified MCU SRAM compatibility.

## Quantization

Dynamic INT8 quantization is restricted to supported linear layers; it does not imply full integer execution of convolution-heavy models. Calibrated static PTQ uses 320 training examples (32 per class) and quantizes supported convolutional and linear modules on the PyTorch x86 CPU backend. Calibration uses training data only. Complete integer-only execution on physical MCU hardware has not been validated.

### GreenNet static PTQ — revised seed-42 benchmark

| Dataset | FP32 / PTQ accuracy (%) | Accuracy change (pp) | FP32 / PTQ size (MB) | Storage reduction | FP32 / PTQ mean CPU latency (ms) | Latency effect |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MNIST | 99.12 / 99.12 | 0.00 | 0.074153 / 0.042757 | 42.3% | 1.729 / 1.815 | 5.0% slower |
| Fashion-MNIST | 91.22 / 91.14 | −0.08 | 0.074153 / 0.042757 | 42.3% | 1.841 / 2.002 | 8.7% slower |
| CIFAR-10 | 85.37 / 85.32 | −0.05 | 0.732137 / 0.226501 | 69.1% | 3.074 / 1.698 | 44.8% faster |

Static PTQ provides consistent serialized-storage reductions, but its host-CPU latency effect is dataset-dependent. It does not establish equivalent speedups on MCU hardware.

## Green Score and sustainability analysis

### Dimensionless multicriteria index

The Green Score is a preference-dependent decision index combining accuracy and normalized resource costs:

$$
G_{\gamma,\mathbf{w}} =
\frac{(A/A_{\mathrm{ref}})^{\gamma}}
{(E/E_{\mathrm{ref}})^{w_E}(S/S_{\mathrm{ref}})^{w_S}(L/L_{\mathrm{ref}})^{w_L}},
\qquad w_E+w_S+w_L=1.
$$

| Symbol | Meaning | Reference |
| --- | --- | ---: |
| `A` | Classification accuracy as a fraction | 1 |
| `E` | Estimated target-task training and validation CO₂e | 0.001 kg |
| `S` | Serialized model size | 1 MB |
| `L` | Mean host-CPU inference latency | 1 ms |
| `γ` | Accuracy preference exponent | 1 by default |
| `wE, wS, wL` | Nonnegative resource weights | 1/3 each by default |

At equal weights, scaling all three cost terms by a common positive factor `λ` scales the score by `λ⁻¹`; scaling only one cost term scales it by `λ⁻¹/³`. The Green Score combines one-time training estimates and per-inference latency as decision criteria; it is not a measured lifecycle-carbon total. A higher score does not by itself establish Pareto dominance.

### Equal-weight Green Scores and preference sensitivity

| Dataset | GreenNet FP32 | MobileNetV2 | GreenNet / MobileNetV2 | GreenNet static PTQ |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 1.2863 | 0.0801 | 16.06× | 1.5205 |
| Fashion-MNIST | 0.8235 | 0.0201 | 40.97× | 0.9613 |
| CIFAR-10 | 0.1932 | 0.0155 | 12.46× | 0.3479 |

The main preference grid crosses 66 nonnegative cost-weight triples on a 0.1 simplex with five accuracy exponents `{0.5, 1, 2, 3, 5}` (330 scenarios per dataset):

| Dataset | GreenNet first | TinyML ResNet-8 first | MobileNetV2 first |
| --- | ---: | ---: | ---: |
| MNIST | 330/330 | 0/330 | 0/330 |
| Fashion-MNIST | 330/330 | 0/330 | 0/330 |
| CIFAR-10 | 161/330 | 169/330 | 0/330 |

The extended exponent grid `{1, 2, 4, 8, 16}` yields:

| Dataset | GreenNet first | TinyML ResNet-8 first | MobileNetV2 first |
| --- | ---: | ---: | ---: |
| MNIST | 330/330 | 0/330 | 0/330 |
| Fashion-MNIST | 330/330 | 0/330 | 0/330 |
| CIFAR-10 | 315/330 | 7/330 | 8/330 |

These scenario counts describe deterministic preferences, not probabilities or statistical evidence of superiority. Rankings depend on the selected accuracy exponent, cost weights, reference values, and emissions-accounting boundary.

## Carbon accounting

CodeCarbon estimates host-side target-task training and validation emissions using hardware power information and carbon-intensity assumptions. The estimates are not direct physical power-meter readings or complete lifecycle inventories.

### Revised benchmark target-task emissions

| Dataset | GreenNet (g CO₂e) | MobileNetV2 (g CO₂e) | GreenNet reduction |
| --- | ---: | ---: | ---: |
| MNIST | 3.569 | 10.457 | 65.9% |
| Fashion-MNIST | 9.958 | 32.066 | 68.9% |
| CIFAR-10 | 38.346 | 52.877 | 27.4% |

### Incremental compression-stage estimates

The following values are from a separate validation-based 30% pruning-recovery ablation and are not added to the main benchmark Green Score denominator:

| Dataset | Model | Unstructured recovery (g CO₂e) | Structured recovery (g CO₂e) |
| --- | --- | ---: | ---: |
| MNIST | GreenNet | 0.216 | 0.185 |
| MNIST | MobileNetV2 | 1.037 | 0.770 |
| Fashion-MNIST | GreenNet | 0.563 | 0.496 |
| Fashion-MNIST | MobileNetV2 | 2.429 | 1.830 |
| CIFAR-10 | GreenNet | 2.217 | 2.071 |
| CIFAR-10 | MobileNetV2 | 3.685 | 3.378 |

Pruning application and short quantization-conversion operations may fall below CodeCarbon's five-second monitoring resolution. Unresolved values are not zero. Estimates from different executions, ablations, and monitoring boundaries are not summed as if they represented one measured lifecycle.

### Hypothetical historical pretraining allocation

The sensitivity analysis uses illustrative GPU-only historical emissions of 12, 64, and 240 kg CO₂e per pretrained checkpoint and assumed downstream reuse counts of 1,000, 10,000, 100,000, and 1,000,000:

$$C_{\mathrm{allocated}}=C_{\mathrm{target}}+\frac{C_{\mathrm{pretrain}}}{N}$$

Four pretrained checkpoints are assigned independent scenario costs. This produces `3⁴ × 4 = 324` deterministic scenarios per dataset. At the illustrative 64-kg cost and 100,000 reuses, the allocation is 0.640 g per downstream application. These are hypothetical assumptions, not measured historical inventories or verified bounds. The scenarios do not establish universal lifecycle superiority for either scratch-trained or pretrained models.

## Host-CPU profiling and edge resource screening

The repository preserves several host profiling executions. They differ in notebook execution, timing protocol, and model subset; their measurements should remain labeled by their source execution and must not be pooled or substituted for the benchmark latencies used in Green Score calculations.

The revised manuscript's archived 24-row host profiling subset reports batch-one CPU latency and serialized model sizes for FP32, dynamic INT8, and static PTQ configurations of GreenNet, TinyML ResNet-8, and MobileNetV2. A separate pruning-deployment execution and a separate host-memory screening execution are documented in the Supplementary Material. These are host-side measurements only.

The hypothetical 1-MB screen is a **serialized file-size screen only**. It does not measure MCU flash fit, SRAM compatibility, peak live activation memory, tensor-arena requirements, runtime overhead, target-device latency, or embedded energy. No physical MCU deployment or embedded-device energy measurement was performed.

## Explainability and dashboard

The manuscript investigates feature localization with Grad-CAM at `stage4.dsblock.pw`, the final pointwise convolution before global average pooling. The visualizations provide qualitative evidence of salient regions in representative examples; they do not prove causal reasoning, class-wide robustness, or the absence of spurious cues.

A Streamlit demonstration is available in the [project video](https://youtu.be/oKFG2GStpWY). The described interface supports dataset selection, predicted class, confidence, softmax probabilities, Grad-CAM heatmaps, and sustainability comparisons. Dashboard timing and memory indicators are host-specific and are not embedded-device benchmarks.

## Reproduction workflow

1. Prepare the official MNIST, Fashion-MNIST, or CIFAR-10 dataset and record its preprocessing and train/validation partition.
2. Select the relevant experimental cohort and record its notebook, configuration, seed, and environment manifest.
3. Train the reference architecture or controlled comparison using the optimizer, scheduler, augmentation, batch size, and epoch budget for that cohort.
4. Select checkpoints using validation accuracy for revised held-out experiments; keep the official test partition out of configuration selection.
5. Run KD, pruning, or quantization with the corresponding checkpoint. Preserve pruning masks throughout recovery and calibrate static PTQ with training images only.
6. Record accuracy, precision, ROC-AUC, parameters, dense GMACs, serialized state size, and host-CPU latency. Preserve the profiling environment and backend with each output.
7. Record CodeCarbon estimates by execution stage. Retain unresolved emissions as unavailable rather than treating them as zero.
8. For paired statistical analyses, preserve seed-level observations and prediction pairs; report effect direction, uncertainty, and the multiple-testing family.

The reference benchmark latency protocol is single-image host-CPU inference with batch size one, one inference thread, ten warm-up passes, and 100 timed forward passes. Separate profiling runs may use different execution environments; consult the corresponding run manifests rather than assuming identical hardware or software versions across sessions.

Relevant software includes Python, PyTorch/TorchVision, CodeCarbon, NumPy, and the Streamlit dashboard stack. Exact dependency versions, checkpoint paths, and executable commands should be taken from the experiment-specific environment manifests and notebook files in the repository.

## Limitations

- CodeCarbon estimates depend on hardware power information, workload behavior, and carbon-intensity assumptions. Historical pretraining and compression-stage costs have separate accounting boundaries.
- Unstructured sparsity does not reduce dense computation or guarantee speedup without sparse-aware kernels and storage.
- No physical MCU deployment, peak MCU SRAM/tensor-arena measurement, target-runtime operator validation, or direct embedded-device energy measurement has been performed.
- MNIST, Fashion-MNIST, and CIFAR-10 do not represent the full complexity of real-world vision deployments. Evaluation on larger, shifted, and domain-specific datasets remains future work.

Future research includes broader domain-specific benchmarks, larger independent seed cohorts, quantization-aware training, preference-aware architecture search, and physical edge-device runtime, memory, and energy validation.

## Author and contact

**Abrar Hossain Zahin**  
Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh

<div align="center">
<a href="https://www.linkedin.com/in/md-abrar-hossain-zahin-3160272a4/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
<a href="https://github.com/Zahin2470"><img src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub"/></a>
<a href="https://www.kaggle.com/code/mdabrarhossainzahin/greennet-cnn-green-computing"><img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle" alt="Kaggle"/></a>
<a href="https://www.researchgate.net/profile/Abrar-Zahin-7"><img src="https://img.shields.io/badge/ResearchGate-00CCBB?style=flat-square&logo=researchgate&logoColor=white" alt="ResearchGate"/></a>
<a href="https://scholar.google.com/citations?user=PggflFIAAAAJ"><img src="https://img.shields.io/badge/Google%20Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white" alt="Google Scholar"/></a>
</div>

### Citation and research status

Please cite the manuscript using its current title: **GreenNet: Accuracy–Resource Trade-offs Between Compact CNN Design and Post-Hoc Compression for Sustainable AI**. The final author list, bibliographic record, DOI, and publication status should follow the accepted or published version when available. No publication acceptance or official MLPerf Tiny certification is implied by this README.

---

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0d9488,34d399&height=110&section=footer&text=Sustainable%20AI%20%C2%B7%20East%20West%20University&fontSize=17&fontColor=ffffff&fontAlignY=72" width="100%" alt="Sustainable AI — East West University"/>
<sub>© 2025–2026 Abrar Hossain Zahin · GreenNet Research Project</sub>
</div>