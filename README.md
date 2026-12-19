<div align="center">
  <img
    src="https://capsule-render.vercel.app/api?type=waving&color=0:0D9488,100:34D399&height=220&section=header&text=%F0%9F%8C%BF%20GreenNet&fontSize=62&fontColor=FFFFFF&fontAlignY=38&desc=Compact%20CNN%20for%20Sustainable%20AI&descAlignY=62"
    width="100%"
    alt="🌿 GreenNet — Compact CNN for Sustainable AI"/>
</div>

<div align="center">

### GreenNet: Accuracy–Resource Trade-offs Between Compact CNN Design and Post-Hoc Compression for Sustainable AI

**Abrar Hossain Zahin**<sup>1</sup>, **Ahmed Abdal Shafi Rasel**<sup>1</sup>, **Muhammad Ali Nayeem**<sup>2,\*</sup>

<sup>1</sup> Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh<br>
<sup>2</sup> Department of Computer Engineering, College of Computer, Qassim University, Buraydah, Saudi Arabia<br>
<sup>\*</sup> Corresponding author

*Under review at Sustainable Computing: Informatics and Systems (SUSCOM).*

![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![Datasets](https://img.shields.io/badge/Benchmarks-MNIST%20%7C%20Fashion--MNIST%20%7C%20CIFAR--10-245b8f)
![Focus](https://img.shields.io/badge/Focus-Compact%20CNN%20%7C%20Green%20AI-2b7a4b)

</div>

---

## Overview

GreenNet is a compact convolutional neural network developed from scratch around depthwise-separable residual blocks. The project studies how compact architectural design and post-training optimization affect classification accuracy, model complexity, serialized storage, host-CPU inference latency, and estimated training-related carbon emissions.

The evaluation covers **MNIST, Fashion-MNIST, and CIFAR-10**. Reference architectures include MobileNetV2, MobileNetV3-Small, EfficientNet-B0, ShuffleNetV2, and an adapted, from-scratch TinyML-oriented ResNet-8. GreenNet is also evaluated with knowledge distillation (KD), mask-preserving unstructured pruning, dependency-aware structured channel pruning, dynamic INT8 quantization, and calibrated static post-training quantization (PTQ).

The objective is to characterize accuracy–resource trade-offs: GreenNet trades a moderate, task-dependent accuracy loss for much lower storage and training emissions.

## Key results at a glance

<table>
  <tr>
    <td align="center" width="25%">
      <h2>123.9×</h2>
      <b>Smaller model file</b><br>
      <sub>MNIST and Fashion-MNIST vs. MobileNetV2</sub>
    </td>
    <td align="center" width="25%">
      <h2>12.5×</h2>
      <b>Smaller model file</b><br>
      <sub>CIFAR-10 vs. MobileNetV2</sub>
    </td>
    <td align="center" width="25%">
      <h2>69.1%</h2>
      <b>Storage reduction</b><br>
      <sub>Maximum reduction with GreenNet static INT8 PTQ</sub>
    </td>
    <td align="center" width="25%">
      <h2>45</h2>
      <b>Model–seed runs</b><br>
      <sub>Primary multi-seed cohort</sub>
    </td>
  </tr>
</table>

## Benchmark results

### Primary multi-seed benchmark (validation-selected)

The primary reproducibility cohort contains three architectures × three datasets × five training seeds (**45 model–seed results**). The seeds are `{42, 123, 246, 456, 1024}`. MobileNetV2 uses ImageNet-pretrained initialization; GreenNet and the adapted TinyML ResNet-8 are trained from scratch.

| Model | MNIST (%) | Fashion-MNIST (%) | CIFAR-10 (%) |
|---|---:|---:|---:|
| **GreenNet** | **99.120 ± 0.072** | **91.274 ± 0.145** | **85.576 ± 0.246** |
| Adapted TinyML ResNet-8 | 99.504 ± 0.022 | 93.064 ± 0.263 | 86.548 ± 0.172 |
| MobileNetV2 | 99.552 ± 0.048 | 94.088 ± 0.136 | 92.146 ± 0.267 |

Values are mean ± sample standard deviation across five training seeds. Seed-matched paired tests favored the comparator models in accuracy for all six comparisons. The Holm-adjusted paired *t*-tests were below 0.05; however, all exact two-sided sign-flip tests returned *p* = 0.0625, the minimum attainable two-sided value with five paired observations. These findings should be interpreted cautiously. The five seeds share the same data split and test set, so this cohort measures variation across training seeds, not across independent data splits.

### Six-architecture reference benchmark (seed 42)

The following table reports the held-out test accuracies for the seed-42 reference benchmark. It compares the six architectures evaluated in the main benchmark; it is kept distinct from the validation-selected 45-run multi-seed cohort reported above.

| Model | MNIST (%) | Fashion-MNIST (%) | CIFAR-10 (%) |
|---|---:|---:|---:|
| **GreenNet** | **99.12** | **91.22** | **85.37** |
| Adapted TinyML ResNet-8 (scratch) | 99.50 | 92.99 | 86.35 |
| MobileNetV2 | 99.58 | 94.19 | 92.49 |
| MobileNetV3-Small | 99.40 | 93.04 | 88.65 |
| EfficientNet-B0 | 99.56 | 94.34 | 93.56 |
| ShuffleNetV2 | 99.48 | 93.63 | 90.36 |

GreenNet's accuracy differences relative to MobileNetV2 are **−0.46 pp**, **−2.97 pp**, and **−7.12 pp** on MNIST, Fashion-MNIST, and CIFAR-10, respectively. Relative to the adapted TinyML ResNet-8, the differences are **−0.38 pp**, **−1.77 pp**, and **−0.98 pp**. These results show that GreenNet prioritizes a smaller resource footprint rather than maximum classification accuracy.
## GreenNet model and resource profile

GreenNet uses a dataset-specific compact architecture built from depthwise-separable residual blocks, followed by global average pooling and a dataset-specific classifier. The grayscale configurations use `base_channels=16`, while the CIFAR-10 configuration uses `base_channels=64`. The grayscale models use 12,698 parameters, while the CIFAR-10 model uses 174,794 parameters. The reported GMAC values are estimated dense architectural operation counts.

| Dataset | Parameters | Dense GMACs | FP32 model size (MB) | Mean host-CPU latency (ms) | Estimated target-task CO₂e (g) |
|---|---:|---:|---:|---:|---:|
| MNIST | 12,698 | 0.001003 | 0.074153 | 1.729 | 3.569 |
| Fashion-MNIST | 12,698 | 0.001003 | 0.074153 | 1.841 | 9.958 |
| CIFAR-10 | 174,794 | 0.016641 | 0.732137 | 3.074 | 38.346 |

Against MobileNetV2, GreenNet's FP32 model file is approximately **123.9× smaller** on MNIST and Fashion-MNIST, and **12.5× smaller** on CIFAR-10. The corresponding parameter-count reductions are approximately 176.1× and 12.8×.

Host-CPU latency was measured with batch size 1, one CPU thread, 10 warm-up iterations, and 300 timed single-image forward passes (three interleaved rounds of 100). Relative to MobileNetV2, the reported GreenNet mean latency is lower by approximately 91.4% on MNIST, 99.5% on Fashion-MNIST, and 99.3% on CIFAR-10. The fine-tuned pretrained baselines contain many subnormal weights, which slow their CPU inference; when MobileNetV2 is timed with subnormal flushing, GreenNet's latency is lower by 82.7%, 81.4%, and 12.3%, respectively (`publication/latency_diagnostic_summary.json`). These are measurements from the evaluated host environment, not estimates of MCU inference speed.

## Optimization and compression results

The table below gives the seed-42 held-out test accuracy of the GreenNet variants. All values are percentages.

| GreenNet configuration | MNIST | Fashion-MNIST | CIFAR-10 |
|---|---:|---:|---:|
| FP32 baseline | 99.12 | 91.22 | 85.37 |
| Knowledge distillation | 99.19 | 91.58 | 86.22 |
| Unstructured pruning, 30% target | 99.13 | 91.10 | 85.89 |
| Structured channel pruning, 30% target | 98.54 | 89.67 | 84.45 |
| Dynamic INT8 | 99.12 | 91.20 | 85.39 |
| Static INT8 PTQ | 99.12 | 91.14 | 85.32 |

### Main observations

- **Knowledge distillation:** improves accuracy by 0.07, 0.36, and 0.85 percentage points on MNIST, Fashion-MNIST, and CIFAR-10, respectively, without increasing the student architecture's parameter count. Its additional training cost is dataset-dependent; the student-only emissions estimate increases on the two grayscale tasks and decreases slightly on CIFAR-10.
- **Unstructured pruning:** the 30% configuration retains 99.13%, 91.10%, and 85.89% test accuracy. Mask-preserving recovery produced zero masked-weight regrowth in the reported pruning sweep. In this implementation, unstructured zeros do not reduce the dense parameter count, dense GMACs, or serialized model size; sparse-aware storage and execution would be needed to turn numerical sparsity into those deployment benefits.
- **Structured pruning:** the 30% target configuration reduces GreenNet to 6,533 parameters and 0.000549 GMACs on each grayscale task, and 87,277 parameters and 0.008677 GMACs on CIFAR-10. The associated test accuracy decreases are shown in the table above.
- **Dynamic INT8:** changes accuracy by 0.00, −0.02, and +0.02 percentage points and reduces serialized storage by approximately 1.6%, 1.6%, and 0.9% on the three datasets, respectively.
- **Static INT8 PTQ:** changes accuracy by 0.00, −0.08, and −0.05 percentage points, while reducing serialized model storage by approximately **42.3%, 42.3%, and 69.1%**. It produces the smallest serialized GreenNet model in each dataset. Quantization is applied to supported operators; complete integer-only execution is not guaranteed.

The validation-based pruning sweeps additionally evaluate 10%–50% targets. At the 50% unstructured target, GreenNet obtains 98.72%, 91.84%, and 86.72% validation accuracy with zero masked-weight regrowth. At the 50% structured target, it retains approximately 3.8K parameters on each grayscale dataset and 46.4K on CIFAR-10, with validation accuracies of 97.06%, 87.94%, and 82.36%, respectively.

## Additional experiments and analysis

The project also reports:

- A 4 × 4 knowledge-distillation hyperparameter ablation across temperature and soft-loss weight.
- Paired multi-seed accuracy comparisons, bootstrap confidence intervals, exact sign-flip tests, and per-sample McNemar error analysis.
- A separate five-seed CIFAR-10 capacity control comparing GreenNet (174,794 parameters) with a width-adjusted TinyML ResNet-8 (174,490 parameters). Mean accuracy is 85.576% versus 86.120%; GreenNet uses approximately 41.2% fewer estimated GMACs, but the ResNet-8 has lower measured host-CPU latency, serialized size, and training emissions in this control.
- A separate five-seed CIFAR-10 MobileNetV2 initialization control. ImageNet initialization improves mean accuracy from 89.564% to 91.176% under the matched target-task recipe; this is an initialization comparison within MobileNetV2, not a causal architecture comparison.
- Carbon-cost analyses of pruning recovery, knowledge distillation, and illustrative pretraining-amortization scenarios. These are reported with separate accounting boundaries rather than combined into an unsupported complete lifecycle total.
- Grad-CAM visualizations of GreenNet (`publication/gradcam_*.json`).
- A Streamlit dashboard for interactive inference, confidence inspection, interpretability, and sustainability-metric comparison, described in the paper; the dashboard application is not part of this repository.

Distinct experiments are kept separate where their checkpoints, selection protocols, or accounting boundaries differ. In particular, the separate CIFAR-10 capacity-control records reproduce the GreenNet checkpoints and predictions from the primary cohort and must not be counted as additional independent GreenNet runs.

## Environmental accounting and interpretation

Training-related CO₂e values are host-side estimates derived from recorded energy use and a stated reference electricity carbon intensity. They are not direct measurements of emissions from deployment. Every CO₂e value in the paper is the logged CodeCarbon energy of a run's training and validation events multiplied by 0.69613 kg CO₂e/kWh, CodeCarbon's carbon intensity for Bangladesh, where the workstation is located. CodeCarbon's own per-event estimates used an IP geolocation that placed part of the run in Quebec. The knowledge-distillation rows of `publication/main_table_3_MNIST.csv` and `publication/main_table_4_Fashion-MNIST.csv` use those per-event estimates, so their `training_co2_kg` and `green_score` differ from the paper, which gives Green Scores of 1.2246 and 0.7198 for these two students. The scripts in [`GreenNet Paper Figures and Tables/`](GreenNet%20Paper%20Figures%20and%20Tables) recompute the paper's values. Historical ImageNet pretraining and additional compression-stage costs are excluded from the primary model comparison unless a separate analysis explicitly adds them. Some short preparation operations fall below the energy logger's sampling resolution; unresolved costs are not treated as zero.

The Green Score is a preference-dependent composite index based on accuracy and selected resource costs. Its rankings depend on the chosen weights, measurement environment, and emissions-accounting boundaries. It is not an absolute sustainability rating or a complete lifecycle assessment.

## Scope and limitations

- Inference latency was measured on a host CPU; no physical microcontroller deployment was performed.
- No embedded-device energy measurement, MCU throughput measurement, peak runtime-memory measurement, or MCU SRAM-fit validation was performed.
- Serialized model size is a file-size measure. It does not establish activation-buffer size, tensor-arena requirements, peak RAM use, or SRAM compatibility.
- GMAC values for quantized variants are FP32 architectural reference counts, not independently measured INT8 operation counts.
- Multi-seed runs share the same data split and test set; they do not quantify data-split variability.
- The adapted TinyML ResNet-8 is a from-scratch research comparator, not a claim of evaluation on certified MLPerf Tiny hardware.

## Repository contents

- [`GreenNet Code Files/`](GreenNet%20Code%20Files): the experiment pipeline (`GreenNet_Local_GPU/`, the orchestrating notebook, the configuration and the experiment matrix).
- [`GreenNet Results Evidence/`](GreenNet%20Results%20Evidence): per-job records, the energy ledger, the frozen selections, and the publication tables and figures produced by the pipeline.
- [`GreenNet Paper Figures and Tables/`](GreenNet%20Paper%20Figures%20and%20Tables): scripts that draw the paper's data figures and generate its result tables from the evidence.

Trained model checkpoints are not included; they are available from the corresponding author on reasonable request.

After the run, one sentence was removed from the free-text note that `greennet/analysis.py` writes into `publication/manuscript_consistency.json`, in both files; no computation or result changed. `project.json` keeps the hash of the code as it ran, and `sha256_manifest.json` lists the edited file's new hash.

## Citation and use

Please cite the associated GreenNet paper when using the model design, experimental results, or analysis. Keep the manuscript, supplementary material, code, and result artifacts synchronized with the same canonical experiment definitions.

---

<div align="center">
  <sub>GreenNet — compact model design, transparent benchmarking, and carefully bounded sustainability analysis.</sub>
</div>