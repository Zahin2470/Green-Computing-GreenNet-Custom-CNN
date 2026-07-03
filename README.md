<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=a7f3d0,34d399&height=180&section=header&text=🌿%20GreenNet&fontSize=60&fontColor=ffffff&fontAlignY=38&desc=Lightweight%20CNN%20for%20Sustainable%20Edge%20AI&descAlignY=58&descColor=e2e8f0&v=lightgreenbg" width="100%"/>
</div>

---

<div align="center">
<h2>GreenNet: A Memory-Efficient Depthwise Separable Residual Architecture and a Multicriteria Evaluation Framework for Sustainable Edge AI</h2>
<p><em>Q1 Journal Submission — Dept. of CSE, East West University, Dhaka, Bangladesh</em></p>
</div>

---

## 👤 Authors

<div align="center">
<table>
  <tr>
    <td align="center">👨‍💻 <b>Author</b></td>
    <td>Abrar Hossain Zahin</td>
  </tr>
  <tr>
    <td align="center">📧 <b>Email</b></td>
    <td>abrarhossain1200@gmail.com</td>
  </tr>
  <tr>
    <td align="center">🏛️ <b>Institution</b></td>
    <td>Dept. of CSE, East West University, Dhaka, Bangladesh</td>
  </tr>
  <tr>
    <td align="center">📊 <b>Datasets</b></td>
    <td>
      <a href="https://www.kaggle.com/datasets/hojjatk/mnist-dataset"><img src="https://img.shields.io/badge/MNIST-Dataset-2196F3?style=flat-square" alt="MNIST"/></a>
      <a href="https://www.kaggle.com/datasets/zalando-research/fashionmnist"><img src="https://img.shields.io/badge/Fashion--MNIST-Dataset-4CAF50?style=flat-square" alt="Fashion-MNIST"/></a>
      <a href="https://www.kaggle.com/datasets/pankrzysiu/cifar10-python"><img src="https://img.shields.io/badge/CIFAR--10-Dataset-FF9800?style=flat-square" alt="CIFAR-10"/></a>
    </td>
  </tr>
  <tr>
    <td align="center">🔗 <b>Connect</b></td>
    <td>
      <a href="https://www.linkedin.com/in/md-abrar-hossain-zahin-3160272a4/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
      <a href="https://github.com/Zahin2470"><img src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub"/></a>
      <a href="https://www.kaggle.com/code/mdabrarhossainzahin/greennet-cnn-green-computing"><img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle"/></a>
      <a href="https://www.researchgate.net/profile/Abrar-Zahin-7"><img src="https://img.shields.io/badge/ResearchGate-00CCBB?style=flat-square&logo=researchgate&logoColor=white" alt="ResearchGate"/></a>
      <a href="https://scholar.google.com/citations?user=PggflFIAAAAJ"><img src="https://img.shields.io/badge/Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white" alt="Google Scholar"/></a>
    </td>
  </tr>
</table>
</div>

---

## 🌍 Why This Matters

<div align="center">
<blockquote>
<em>"Training a large AI model can emit CO₂ equivalent to <strong>five car lifetimes</strong>"</em> — Strubell et al., 2019
</blockquote>
</div>

<div align="center">
<table>
  <tr>
    <td align="center" width="200" style="padding:20px;">
      <h1 style="color:#2ea043; margin:0;">121×</h1>
      <b>Smaller than MobileNetV2</b><br/>
      <sub>0.076 MB vs 9.19 MB on MNIST</sub>
    </td>
    <td align="center" width="200" style="padding:20px;">
      <h1 style="color:#2ea043; margin:0;">2.86×</h1>
      <b>Less CO₂ Emissions</b><br/>
      <sub>Measured via CodeCarbon</sub>
    </td>
    <td align="center" width="200" style="padding:20px;">
      <h1 style="color:#2ea043; margin:0;">10.7×</h1>
      <b>Higher Green Score</b><br/>
      <sub>vs MobileNetV2 on MNIST</sub>
    </td>
    <td align="center" width="200" style="padding:20px;">
      <h1 style="color:#2ea043; margin:0;">88.26%</h1>
      <b>CIFAR-10 with KD</b><br/>
      <sub>Zero extra inference cost</sub>
    </td>
  </tr>
</table>
</div>

---

## 📊 Benchmark Results at a Glance

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="center">MNIST</th>
      <th align="center">Fashion-MNIST</th>
      <th align="center">CIFAR-10</th>
      <th align="center">Params</th>
      <th align="center">Size</th>
      <th align="center">Green Score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>GreenNet</b></td>
      <td align="center"><b>99.23%</b></td>
      <td align="center"><b>91.68%</b></td>
      <td align="center"><b>86.20%</b></td>
      <td align="center"><b>12,698</b></td>
      <td align="center"><b>0.076 MB</b></td>
      <td align="center">🥇 <b>Best</b></td>
    </tr>
    <tr>
      <td align="left">GreenNet + KD</td>
      <td align="center">99.33%</td>
      <td align="center">92.02%</td>
      <td align="center">88.26%</td>
      <td align="center">12,698</td>
      <td align="center">0.076 MB</td>
      <td align="center">🌿</td>
    </tr>
    <tr>
      <td align="left">GreenNet Struct. 30%</td>
      <td align="center">98.25%</td>
      <td align="center">89.50%</td>
      <td align="center">84.20%</td>
      <td align="center">6,533</td>
      <td align="center">0.048 MB</td>
      <td align="center">🌿</td>
    </tr>
    <tr>
      <td align="left">MobileNetV2</td>
      <td align="center">99.57%</td>
      <td align="center">94.40%</td>
      <td align="center">92.58%</td>
      <td align="center">2,270,270</td>
      <td align="center">9.19 MB</td>
      <td align="center">❌</td>
    </tr>
    <tr>
      <td align="left">MobileNetV3-Small</td>
      <td align="center">99.50%</td>
      <td align="center">93.26%</td>
      <td align="center">89.35%</td>
      <td align="center">1,527,818</td>
      <td align="center">6.25 MB</td>
      <td align="center">❌</td>
    </tr>
    <tr>
      <td align="left">SufficientNetV2</td>
      <td align="center">99.44%</td>
      <td align="center">93.47%</td>
      <td align="center">90.86%</td>
      <td align="center">1,263,422</td>
      <td align="center">5.23 MB</td>
      <td align="center">❌</td>
    </tr>
    <tr>
      <td align="left">EfficientNet-B0</td>
      <td align="center">99.54%</td>
      <td align="center">94.48%</td>
      <td align="center">93.28%</td>
      <td align="center">4,061,847</td>
      <td align="center">16.38 MB</td>
      <td align="center">❌</td>
    </tr>
  </tbody>
</table>
<blockquote>🌿 GreenNet achieves <strong>4.8×–10.4×</strong> higher Green Score than all pretrained baselines</blockquote>
</div>

---

## 🔑 Key Contributions

<div align="center">
<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Contribution</th>
      <th>Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">1</td>
      <td>🏗️ <b>GreenNet Architecture</b></td>
      <td>From-scratch DSC CNN · Residual blocks · 12.7K–175K params · Under 0.74 MB</td>
    </tr>
    <tr>
      <td align="center">2</td>
      <td>📊 <b>Multi-Dataset Benchmark</b></td>
      <td>3 datasets · 4 baselines · 10 metrics · MNIST · Fashion-MNIST · CIFAR-10</td>
    </tr>
    <tr>
      <td align="center">3</td>
      <td>🎓 <b>Knowledge Distillation</b></td>
      <td>MobileNetV2 teacher → GreenNet student · 4×4 T–α ablation · Zero inference cost</td>
    </tr>
    <tr>
      <td align="center">4</td>
      <td>🌱 <b>Green Score (Novel)</b></td>
      <td>Acc / (CO₂ × Size × Latency)^(1/3) · 2.7×–10.7× above all baselines</td>
    </tr>
    <tr>
      <td align="center">5</td>
      <td>✂️ <b>Progressive Pruning</b></td>
      <td>Unstructured L1 + Structured Channel · 10%→50% sparsity sweep · All models</td>
    </tr>
    <tr>
      <td align="center">6</td>
      <td>🔍 <b>Interpretability (XAI)</b></td>
      <td>Grad-CAM on stage4.dsblock.pw · Semantically meaningful attention maps</td>
    </tr>
    <tr>
      <td align="center">7</td>
      <td>📈 <b>Statistical Rigour</b></td>
      <td>N=3 seeds · Paired t-test (p&lt;0.001) · Cohen's d&gt;15 · Bootstrap 95% CI</td>
    </tr>
    <tr>
      <td align="center">8</td>
      <td>🚀 <b>Edge Deployment</b></td>
      <td>ONNX export · CPU latency &lt;2.5ms · Sub-0.22MB at all sparsity levels</td>
    </tr>
  </tbody>
</table>
</div>

---

## 🌱 Green Score Formula

<div align="center">

$$\text{GreenScore} = \frac{\text{Accuracy}}{(\text{CO}_2\text{(kg)} \times \text{Size(MB)} \times \text{Latency(ms)})^{1/3}}$$

<table>
  <thead>
    <tr>
      <th align="left">Dataset</th>
      <th align="center">GreenNet</th>
      <th align="center">MobileNetV2</th>
      <th align="center">Advantage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">MNIST</td>
      <td align="center">105.52</td>
      <td align="center">9.88</td>
      <td align="center"><b>10.7×</b></td>
    </tr>
    <tr>
      <td align="left">Fashion-MNIST</td>
      <td align="center">64.08</td>
      <td align="center">6.45</td>
      <td align="center"><b>9.9×</b></td>
    </tr>
    <tr>
      <td align="left">CIFAR-10</td>
      <td align="center">13.10</td>
      <td align="center">4.8</td>
      <td align="center"><b>2.7×</b></td>
    </tr>
  </tbody>
</table>
</div>

---

## 🔬 Statistical Validation

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">Dataset</th>
      <th align="center">Mean Acc</th>
      <th align="center">±Std</th>
      <th align="center">95% CI</th>
      <th align="center">vs MobileNetV2</th>
      <th align="center">Cohen's d</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">MNIST</td>
      <td align="center">0.9923</td>
      <td align="center">±0.0003</td>
      <td align="center">[0.9917, 0.9923]</td>
      <td align="center">p&lt;0.001 ***</td>
      <td align="center">15.1 (large)</td>
    </tr>
    <tr>
      <td align="left">Fashion-MNIST</td>
      <td align="center">0.9145</td>
      <td align="center">±0.0010</td>
      <td align="center">[0.9135, 0.9154]</td>
      <td align="center">p&lt;0.001 ***</td>
      <td align="center">24.0 (large)</td>
    </tr>
    <tr>
      <td align="left">CIFAR-10</td>
      <td align="center">0.8579</td>
      <td align="center">±0.0029</td>
      <td align="center">[0.8549, 0.8608]</td>
      <td align="center">p&lt;0.001 ***</td>
      <td align="center">27.9 (large)</td>
    </tr>
  </tbody>
</table>
<blockquote>All Green Score advantages confirmed statistically significant (N=3 seeds, paired t-test)</blockquote>
</div>

---

## 🌐 Run the Demo

<div align="center">
<table>
  <tr>
    <th align="center">🚀 Streamlit Demo</th>
    <th align="center">🔌 Model Deployment</th>
    <th align="center">🌱 Sustainability</th>
  </tr>
  <tr>
    <td align="center">
      <a href="."><img src="https://img.shields.io/badge/Streamlit-Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit Demo"/></a>
    </td>
    <td align="center">
      <a href="."><img src="https://img.shields.io/badge/ONNX-Export%20Ready-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Export"/></a>
    </td>
    <td align="center">
      <a href="."><img src="https://img.shields.io/badge/CO₂-CodeCarbon%20Tracked-2ea043?style=for-the-badge" alt="CodeCarbon"/></a>
    </td>
  </tr>
</table>
</div>

---

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=1e6501,2d9e08&height=120&section=footer&text=Sustainable%20AI%20%C2%B7%20East%20West%20University%20%C2%B7%20Dhaka%2C%20Bangladesh&fontSize=14&fontColor=gold&fontAlignY=70" width="100%"/>
<sub>© 2025–2026 Abrar Hossain Zahin · East West University · Q1 Journal Submission</sub>
</div>
