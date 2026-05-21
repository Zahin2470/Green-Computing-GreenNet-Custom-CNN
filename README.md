<div align="center">

<!-- Hero Banner -->
<p style="background: linear-gradient(135deg, #134e0a, #22c55e); color: #facc15; font-size: 180%; font-weight: 800; text-align: center; border-radius: 16px; border: 3px solid #facc15; padding: 30px 40px; letter-spacing: 1.5px; box-shadow: 0 10px 25px rgba(0,0,0,0.15); margin-bottom: 20px;">
🌿 GreenNet: Lightweight Custom CNN for Sustainable AI
</p>

<h3>Benchmarking Architectural Efficiency & Carbon Footprint on MNIST & CIFAR-10</h3>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/License-MIT-facc15?style=for-the-badge)](LICENSE)

</div>

---

## 👤 Author & Affiliation

<div align="center">

| Section | Details |
| :--- | :--- |
| **👨‍💻 Author** | **Abrar Hossain Zahin** |
| **📧 Email** | abrarhossain1200@gmail.com |
| **🏛️ Institution** | Dept. of Computer Science & Engineering, East West University, Dhaka, Bangladesh |
| **📄 Target Venue** | *Q2 Journal on Green & Sustainable Computing* |
| **🗃️ Datasets** | [![MNIST](https://img.shields.io/badge/Dataset-MNIST-blue?style=flat-square)](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) [![CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-orange?style=flat-square)](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python) |
| **🎓 Profiles** | [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/md-abrar-hossain-zahin-3160272a4/) [![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/mdabrarhossainzahin) [![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?style=flat-square&logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Abrar-Zahin-7) [![Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=PggflFIAAAAJ&hl=en) |

</div>

---

## 🌍 Why This Matters (The Green AI Imperative)

> ⚠️ *“Training a single deep learning model can emit up to **5x the lifetime greenhouse gas emissions** of an average American car (including manufacture).”* — **Strubell et al., 2019**

As deep neural networks balloon in scale, edge deployment becomes virtually impossible due to rigid resource constraints and large carbon prints. **GreenNet** challenges this paradigm by utilizing **Depthwise Separable Convolutions (DSC)** and custom structural topology to achieve competitive performance at a microscopic footprint.

### 📊 Performance at a Glance

<div align="center">

| 🏗️ Footprint | 📉 Carbon Savings | 🎯 MNIST Top-1 | 🎓 CIFAR-10 (KD) |
| :---: | :---: | :---: | :---: |
| <font size="5">**121×**</font><br>Smaller than MobileNetV2<br>`0.076 MB vs 9.19 MB` | <font size="5">**2.86×**</font><br>Less $\text{CO}_2$ Emissions<br>`Tracked via CodeCarbon` | <font size="5">**99.22%**</font><br>Accuracy<br>`Only 12,698 Parameters` | <font size="5">**85.27%**</font><br>Accuracy via Teacher-Student<br>`Sub-2MB Deployment Size` |

</div>

---

## 🔑 Key Contributions

* **🏗️ GreenNet Custom Architecture:** An optimized, custom-designed CNN explicitly built using Depthwise Separable Convolutions and Residual Links keeping raw parameters underneath $\approx 12.7\text{K}$.
* **🎓 Cross-Model Knowledge Distillation:** Transferred high-order features from a heavy pre-trained `MobileNetV2` (Teacher) down to our lightweight `GreenNet` (Student) to significantly bump complex spatial representations (CIFAR-10).
* **🌱 Mathematical Novelty (Green Score):** Formulated a holistic multi-objective evaluation engine to balance trade-offs beyond basic top-1 accuracy metrics:
  $$\text{Green Score} = \frac{\text{Accuracy}}{\sqrt[3]{\text{Carbon Output } (\text{kg}) \times \text{Size } (\text{MB}) \times \text{Latency } (\text{ms})}}$$
* **✂️ Progressive Sparsity Sweeps:** Executed a systematic unstructured global pruning sweep ($10\%$ to $60\%$) across multiple baseline models to chart degradation versus compression rates.
* **📊 Exhaustive Benchmark Matrix:** Built a multi-tier profile covering $8$ variations across $10$ separate execution metrics, calculating $160+$ verification checkpoints.

---

## 🛠️ System Architecture & Framework Pipeline

The pipeline treats environmental cost as a core optimization goal alongside validation error.
