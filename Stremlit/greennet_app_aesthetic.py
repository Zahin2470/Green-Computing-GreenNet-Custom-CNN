"""
GreenNet: Interactive Inference + Grad-CAM Visualization
Author: Abrar Hossain Zahin
Research Paper: "GreenNet: An Efficient DSC-based Architecture for Multi-Dataset Classification"
Dept. of CSE, East West University, Dhaka, Bangladesh
run: streamlit run greennet_app_aesthetic.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time, os, io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import plotly.graph_objects as go
from torchvision import transforms

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GreenNet Demo",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

  :root {
    --bg-0:#020617;
    --bg-1:#07130d;
    --panel:rgba(15,23,42,.76);
    --panel-2:rgba(2,6,23,.62);
    --panel-3:rgba(20,83,45,.16);
    --stroke:rgba(148,163,184,.18);
    --stroke-strong:rgba(74,222,128,.34);
    --text:#ecfdf5;
    --muted:#94a3b8;
    --muted-2:#64748b;
    --green:#22c55e;
    --green-2:#4ade80;
    --cyan:#38bdf8;
    --lime:#a3e635;
    --amber:#f59e0b;
    --red:#fb7185;
    --shadow:0 24px 80px rgba(0,0,0,.40);
    --radius:24px;
  }

  html, body, [class*="css"] {
    font-family:'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    background:
      radial-gradient(circle at 10% 0%, rgba(34,197,94,.20), transparent 34%),
      radial-gradient(circle at 88% 12%, rgba(56,189,248,.15), transparent 30%),
      linear-gradient(135deg, #020617 0%, #06130c 48%, #07110f 100%) !important;
    color:var(--text);
  }

  #MainMenu, footer, header {visibility:hidden;}
  .stDeployButton {display:none;}
  .main .block-container {padding:1.35rem 2rem 2rem; max-width:1480px;}

  [data-testid="stSidebar"] {
    background:
      linear-gradient(180deg, rgba(2,6,23,.98), rgba(3,20,12,.98)) !important;
    border-right:1px solid var(--stroke);
    box-shadow:12px 0 40px rgba(0,0,0,.22);
  }

  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stRadio label,
  [data-testid="stSidebar"] .stSlider label {
    color:var(--muted)!important;
    font-family:'JetBrains Mono', monospace!important;
    font-size:11px!important;
    letter-spacing:.08em;
    text-transform:uppercase;
  }

  [data-testid="stFileUploader"] {
    border:1px dashed rgba(74,222,128,.34)!important;
    border-radius:20px!important;
    background:rgba(15,23,42,.54)!important;
    padding:.35rem!important;
  }

  div[data-testid="stImage"] img {
    border-radius:22px;
    border:1px solid var(--stroke);
    box-shadow:0 20px 50px rgba(0,0,0,.32);
  }

  .stButton>button {
    width:100%;
    border:1px solid rgba(74,222,128,.40);
    border-radius:16px;
    background:linear-gradient(135deg, rgba(34,197,94,.22), rgba(56,189,248,.12));
    color:#dcfce7;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
    font-weight:600;
    letter-spacing:.04em;
    padding:.82rem 1rem;
    transition:all .20s ease;
    box-shadow:0 14px 35px rgba(34,197,94,.08);
  }
  .stButton>button:hover {
    transform:translateY(-1px);
    border-color:rgba(74,222,128,.78);
    background:linear-gradient(135deg, rgba(34,197,94,.34), rgba(56,189,248,.20));
    color:white;
    box-shadow:0 18px 48px rgba(34,197,94,.18);
  }

  .stSelectbox>div>div, .stRadio, .stSlider {
    color:var(--text)!important;
  }

  .glass {
    position:relative;
    background:linear-gradient(180deg, rgba(15,23,42,.78), rgba(2,6,23,.58));
    border:1px solid var(--stroke);
    border-radius:var(--radius);
    box-shadow:var(--shadow);
    backdrop-filter: blur(18px);
  }

  .glass-soft {
    background:rgba(15,23,42,.52);
    border:1px solid var(--stroke);
    border-radius:22px;
    box-shadow:0 18px 50px rgba(0,0,0,.24);
  }

  .hero {
    overflow:hidden;
    padding:30px 34px;
    margin-bottom:22px;
  }
  .hero:before {
    content:"";
    position:absolute;
    inset:-2px;
    background:
      radial-gradient(circle at 78% 20%, rgba(74,222,128,.26), transparent 26%),
      radial-gradient(circle at 92% 70%, rgba(56,189,248,.18), transparent 22%),
      linear-gradient(120deg, rgba(34,197,94,.10), transparent 44%);
    pointer-events:none;
  }
  .hero-grid {
    position:relative;
    display:grid;
    grid-template-columns:1.6fr .9fr;
    gap:22px;
    align-items:center;
  }
  .eyebrow {
    display:inline-flex;
    align-items:center;
    gap:8px;
    padding:7px 11px;
    border:1px solid rgba(74,222,128,.28);
    background:rgba(34,197,94,.10);
    border-radius:999px;
    color:#bbf7d0;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:.08em;
    text-transform:uppercase;
    margin-bottom:14px;
  }
  .pulse-dot {
    width:8px;
    height:8px;
    border-radius:999px;
    background:var(--green-2);
    box-shadow:0 0 0 0 rgba(74,222,128,.80);
    animation:pulse 1.9s infinite;
  }
  @keyframes pulse {
    0% {box-shadow:0 0 0 0 rgba(74,222,128,.72);}
    70% {box-shadow:0 0 0 12px rgba(74,222,128,0);}
    100% {box-shadow:0 0 0 0 rgba(74,222,128,0);}
  }
  .hero h1 {
    margin:0;
    font-size:clamp(36px, 5vw, 68px);
    line-height:.95;
    letter-spacing:-.06em;
    font-weight:800;
    color:white;
  }
  .hero h1 span {
    background:linear-gradient(90deg, #4ade80, #a3e635, #38bdf8);
    -webkit-background-clip:text;
    background-clip:text;
    color:transparent;
  }
  .hero p {
    margin:16px 0 0;
    max-width:780px;
    color:#cbd5e1;
    font-size:15px;
    line-height:1.7;
  }
  .hero-side {
    border:1px solid rgba(148,163,184,.16);
    background:rgba(2,6,23,.34);
    border-radius:22px;
    padding:18px;
  }
  .orb {
    height:132px;
    border-radius:24px;
    background:
      radial-gradient(circle at 52% 42%, rgba(163,230,53,.95) 0 7%, transparent 8%),
      radial-gradient(circle at 52% 42%, rgba(34,197,94,.38) 0 26%, transparent 27%),
      conic-gradient(from 140deg, rgba(34,197,94,.18), rgba(56,189,248,.24), rgba(163,230,53,.26), rgba(34,197,94,.18));
    border:1px solid rgba(74,222,128,.22);
    position:relative;
    overflow:hidden;
  }
  .orb:after {
    content:"DSC";
    position:absolute;
    inset:auto 18px 16px auto;
    font-family:'JetBrains Mono', monospace;
    color:rgba(236,253,245,.72);
    letter-spacing:.16em;
    font-weight:700;
  }

  .tag-row {
    display:flex;
    flex-wrap:wrap;
    gap:8px;
    margin-top:18px;
  }
  .chip {
    display:inline-flex;
    align-items:center;
    gap:6px;
    padding:7px 10px;
    border-radius:999px;
    border:1px solid rgba(148,163,184,.16);
    background:rgba(15,23,42,.55);
    color:#d1fae5;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:.02em;
  }
  .chip strong {color:#86efac;}

  .section-label {
    margin:0 0 13px;
    color:#86efac;
    font-family:'JetBrains Mono', monospace;
    font-weight:700;
    font-size:11px;
    letter-spacing:.12em;
    text-transform:uppercase;
  }
  .section-label:after {
    content:"";
    display:block;
    height:1px;
    width:100%;
    margin-top:10px;
    background:linear-gradient(90deg, rgba(74,222,128,.52), rgba(148,163,184,.08), transparent);
  }

  .metric-grid {
    display:grid;
    grid-template-columns:repeat(4, minmax(130px, 1fr));
    gap:14px;
    margin:16px 0 22px;
  }
  .metric-badge {
    position:relative;
    overflow:hidden;
    background:linear-gradient(180deg, rgba(15,23,42,.72), rgba(2,6,23,.58));
    border:1px solid var(--stroke);
    border-radius:22px;
    padding:16px 16px;
    min-height:104px;
  }
  .metric-badge:before {
    content:"";
    position:absolute;
    inset:0;
    background:radial-gradient(circle at 90% 10%, rgba(74,222,128,.16), transparent 35%);
    pointer-events:none;
  }
  .metric-badge .val {
    position:relative;
    display:block;
    color:white;
    font-size:26px;
    font-weight:800;
    letter-spacing:-.04em;
    line-height:1.15;
  }
  .metric-badge .lbl {
    position:relative;
    display:block;
    margin-top:8px;
    color:var(--muted);
    font-family:'JetBrains Mono', monospace;
    font-size:10px;
    letter-spacing:.10em;
    text-transform:uppercase;
  }
  .metric-badge .hint {
    position:relative;
    display:block;
    margin-top:8px;
    color:#86efac;
    font-size:12px;
  }

  .panel {
    padding:20px;
    margin-bottom:18px;
  }
  .prediction-card {
    padding:24px;
    border-radius:28px;
    border:1px solid rgba(74,222,128,.38);
    background:
      radial-gradient(circle at 18% 20%, rgba(74,222,128,.22), transparent 34%),
      linear-gradient(135deg, rgba(20,83,45,.70), rgba(2,6,23,.56));
    box-shadow:0 24px 80px rgba(34,197,94,.14);
  }
  .prediction-card .label {
    color:#bbf7d0;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:.14em;
    text-transform:uppercase;
  }
  .prediction-card .class {
    margin-top:8px;
    color:white;
    font-size:48px;
    font-weight:800;
    letter-spacing:-.05em;
    line-height:.95;
  }
  .prediction-card .conf {
    margin-top:12px;
    color:#d1fae5;
    font-family:'JetBrains Mono', monospace;
    font-size:13px;
  }

  .top-card {
    border-radius:20px;
    padding:16px;
    background:rgba(15,23,42,.62);
    border:1px solid var(--stroke);
    text-align:center;
  }
  .top-card .medal {font-size:28px;}
  .top-card .name {
    display:block;
    margin-top:6px;
    color:white;
    font-size:16px;
    font-weight:700;
  }
  .top-card .prob {
    display:block;
    margin-top:4px;
    color:#86efac;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
  }

  .co2-bar-bg {
    height:10px;
    overflow:hidden;
    border-radius:999px;
    background:rgba(148,163,184,.13);
    border:1px solid rgba(148,163,184,.08);
  }
  .co2-bar-fill {
    height:100%;
    border-radius:999px;
    background:linear-gradient(90deg, #22c55e, #a3e635);
    box-shadow:0 0 20px rgba(74,222,128,.35);
  }
  .co2-row {
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:12px;
    margin-bottom:8px;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    color:#cbd5e1;
  }

  .warn-box {
    background:rgba(245,158,11,.10);
    border:1px solid rgba(245,158,11,.42);
    color:#fef3c7;
    border-radius:18px;
    padding:13px 15px;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
    margin-bottom:16px;
  }

  .placeholder {
    min-height:430px;
    display:flex;
    flex-direction:column;
    align-items:center;
    justify-content:center;
    text-align:center;
    border:1px dashed rgba(148,163,184,.25);
    border-radius:28px;
    background:linear-gradient(180deg, rgba(15,23,42,.52), rgba(2,6,23,.42));
  }
  .placeholder .icon {
    width:74px;
    height:74px;
    display:grid;
    place-items:center;
    border-radius:24px;
    background:rgba(34,197,94,.12);
    border:1px solid rgba(74,222,128,.24);
    font-size:36px;
    margin-bottom:18px;
  }
  .placeholder h3 {
    margin:0;
    color:white;
    font-size:24px;
    letter-spacing:-.03em;
  }
  .placeholder p {
    margin:10px 0 0;
    color:var(--muted);
    font-size:14px;
    line-height:1.6;
  }

  .pipeline-step {
    display:grid;
    grid-template-columns:92px 1fr 78px;
    gap:12px;
    align-items:center;
    padding:12px 14px;
    margin-bottom:9px;
    border-radius:16px;
    background:rgba(15,23,42,.56);
    border:1px solid rgba(148,163,184,.14);
  }
  .pipeline-step .stage {
    color:#86efac;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    font-weight:700;
  }
  .pipeline-step .op {
    color:#e2e8f0;
    font-size:13px;
  }
  .pipeline-step .out {
    color:#94a3b8;
    text-align:right;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
  }

  .sidebar-brand {
    padding:18px;
    border-radius:24px;
    background:
      radial-gradient(circle at 20% 20%, rgba(74,222,128,.20), transparent 38%),
      linear-gradient(160deg, rgba(15,23,42,.88), rgba(2,6,23,.62));
    border:1px solid rgba(74,222,128,.20);
    margin-bottom:16px;
  }
  .sidebar-brand .name {
    color:white;
    font-weight:800;
    font-size:24px;
    letter-spacing:-.04em;
  }
  .sidebar-brand .sub {
    margin-top:5px;
    color:#94a3b8;
    font-family:'JetBrains Mono', monospace;
    font-size:10px;
    letter-spacing:.12em;
    text-transform:uppercase;
  }
  .mini-code {
    padding:13px;
    border-radius:16px;
    background:rgba(2,6,23,.48);
    border:1px solid rgba(148,163,184,.12);
    color:#cbd5e1;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    line-height:1.9;
  }
  .mini-code b {color:#86efac;}
  .gradcam-caption {
    color:#94a3b8;
    text-align:center;
    font-family:'JetBrains Mono', monospace;
    font-size:10px;
    letter-spacing:.04em;
    margin-top:7px;
  }

  hr {border-color:rgba(148,163,184,.15);}
  .stTabs [data-baseweb="tab-list"] {gap:10px;}
  .stTabs [data-baseweb="tab"] {
    border-radius:999px;
    padding:10px 16px;
    background:rgba(15,23,42,.48);
    border:1px solid rgba(148,163,184,.14);
    color:#cbd5e1;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
  }
  .stTabs [aria-selected="true"] {
    background:linear-gradient(135deg, rgba(34,197,94,.26), rgba(56,189,248,.14)) !important;
    border-color:rgba(74,222,128,.36)!important;
    color:white!important;
  }

  @media (max-width: 900px) {
    .hero-grid, .metric-grid {grid-template-columns:1fr;}
    .main .block-container {padding:1rem;}
    .prediction-card .class {font-size:38px;}
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# GREENNET ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dw    = nn.Conv2d(in_ch, in_ch,  3, padding=1, groups=in_ch, bias=False)
        self.pw    = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn_dw = nn.BatchNorm2d(in_ch)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.act   = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.act(self.bn_dw(self.dw(x)))
        x = self.act(self.bn_pw(self.pw(x)))
        return x


class ResidualDSBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dsblock = DepthwiseSeparableBlock(in_ch, out_ch)
        self.skip    = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.dsblock(x) + self.skip(x))


class GreenNet(nn.Module):
    def __init__(self, num_classes=10, in_channels=1, base_channels=16):
        super().__init__()
        c1,c2 = base_channels, base_channels*2
        c3,c4 = base_channels*3, base_channels*4
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1), nn.ReLU6(inplace=True), nn.MaxPool2d(2,2))
        self.stage2 = nn.Sequential(ResidualDSBlock(c1,c2), nn.MaxPool2d(2,2))
        self.stage3 = ResidualDSBlock(c2, c3)
        self.stage4 = ResidualDSBlock(c3, c4)
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.drop   = nn.Dropout(0.2)
        self.fc     = nn.Linear(c4, num_classes)

    def forward(self, x):
        x = self.stage1(x); x = self.stage2(x)
        x = self.stage3(x); x = self.stage4(x)
        x = self.gap(x);    x = x.view(x.size(0),-1)
        x = self.drop(x);   return self.fc(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# GRAD-CAM
# Target: model.stage4.dsblock.pw  ← last PW Conv 1×1 before GAP
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """Grad-CAM for GreenNet. Hooks into stage4.dsblock.pw."""

    def __init__(self, model: GreenNet):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._hooks      = []
        self._register()

    def _register(self):
        target = self.model.stage4.dsblock.pw

        def fwd(module, inp, out):
            self.activations = out.detach()

        def bwd(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._hooks.append(target.register_forward_hook(fwd))
        self._hooks.append(target.register_full_backward_hook(bwd))

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __call__(self, tensor: torch.Tensor, category: int = None):
        """
        Returns cam (H,W in [0,1]), pred_class (int), pred_conf (float).
        """
        self.model.eval()
        tensor = tensor.requires_grad_(True)

        output = self.model(tensor)
        probs  = F.softmax(output, dim=1)
        if category is None:
            category = output.argmax(dim=1).item()
        conf = probs[0, category].item()

        self.model.zero_grad()
        output[0, category].backward()

        weights = self.gradients.mean(dim=[2,3], keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = F.relu(cam)

        H, W = tensor.shape[2], tensor.shape[3]
        cam  = F.interpolate(cam, (H,W), mode='bilinear', align_corners=False)
        cam  = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, category, conf


DENORM = {
    'mnist':   {'mean':(0.1307,),                    'std':(0.3081,)},
    'fashion': {'mean':(0.2860,),                    'std':(0.3530,)},
    'cifar10': {'mean':(0.4914,0.4822,0.4465),       'std':(0.2023,0.1994,0.2010)},
}

DS_KEY = {'MNIST':'mnist','Fashion-MNIST':'fashion','CIFAR-10':'cifar10'}


def _denorm(tensor: torch.Tensor, cfg: dict, ds_key: str) -> np.ndarray:
    img = tensor.squeeze().cpu().numpy()
    if cfg.get("normalize", True):
        stats = DENORM[ds_key]
        mean  = np.array(stats['mean'])
        std   = np.array(stats['std'])
        if img.ndim == 2:
            img = (img * std[0] + mean[0])
            rgb = np.stack([img]*3, axis=-1)
        elif img.shape[0] == 1:
            img = (img[0] * std[0] + mean[0])
            rgb = np.stack([img]*3, axis=-1)
        else:
            rgb = img.transpose(1,2,0) * std + mean
    else:
        raw_scale = cfg.get("raw_scale", 1.0)
        img = img / raw_scale
        if img.ndim == 2:
            rgb = np.stack([img]*3, axis=-1)
        elif img.shape[0] == 1:
            rgb = np.stack([img[0]]*3, axis=-1)
        else:
            rgb = img.transpose(1,2,0)
    return np.clip(rgb, 0, 1)


def get_gradcam_map(model, tensor, category=None):
    gc = GradCAM(model)
    cam, pred, conf = gc(tensor, category)
    gc.remove()
    return cam, pred, conf


def render_gradcam_figure(tensor, cam, pred_class, pred_conf,
                          class_names, cfg, ds_key, alpha=0.5):
    """
    Returns a matplotlib Figure with 3 panels:
    Original | Heatmap | Overlay + label
    """
    img_rgb  = _denorm(tensor, cfg, ds_key)
    colormap = matplotlib.colormaps['jet']
    heatmap  = colormap(cam)[:,:,:3]
    overlay  = np.clip((1-alpha)*img_rgb + alpha*heatmap, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3),
                             facecolor='#161b22',
                             gridspec_kw={'wspace': 0.08})

    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.axis('off')

    # Panel 1 — Original
    axes[0].imshow(img_rgb, cmap='gray' if ds_key != 'cifar10' else None,
                   interpolation='nearest')
    axes[0].set_title('Original', color='#7d8590',
                      fontsize=9, fontfamily='monospace', pad=6)

    # Panel 2 — Heatmap
    hm = axes[1].imshow(cam, cmap='jet', interpolation='bilinear')
    axes[1].set_title('Grad-CAM', color='#7d8590',
                      fontsize=9, fontfamily='monospace', pad=6)

    # Panel 3 — Overlay with label
    axes[2].imshow(overlay, interpolation='bilinear')
    axes[2].set_title(
        f'{class_names[pred_class]}  {pred_conf*100:.1f}%',
        color='#3fb950', fontsize=9, fontweight='bold',
        fontfamily='monospace', pad=6)

    # Colorbar on heatmap
    cbar = fig.colorbar(hm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors='#7d8590', labelsize=7)
    cbar.outline.set_edgecolor('#30363d')

    fig.patch.set_facecolor('#161b22')
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# DATASET CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATASET_CONFIG = {
    "MNIST": {
        "in_channels":1,"base_channels":16,"img_size":28,
        "weights_file":"greennet_mnist.pth",
        "mean":(0.1307,),"std":(0.3081,),
        "normalize":False,"raw_scale":255.0,
        "classes":[str(i) for i in range(10)],
        "co2_greennet":0.000637,"co2_mobilenet":0.001821,
        "emoji":"🔢","desc":"Handwritten digit recognition · 28×28 grayscale",
    },
    "Fashion-MNIST": {
        "in_channels":1,"base_channels":16,"img_size":28,
        "weights_file":"greennet_fashion.pth",
        "mean":(0.2860,),"std":(0.3530,),
        "normalize":False,"raw_scale":255.0,
        "classes":["T-shirt","Trouser","Pullover","Dress","Coat",
                   "Sandal","Shirt","Sneaker","Bag","Ankle boot"],
        "co2_greennet":0.000850,"co2_mobilenet":0.002100,
        "emoji":"👗","desc":"Clothing article recognition · 28×28 grayscale",
    },
    "CIFAR-10": {
        "in_channels":3,"base_channels":64,"img_size":32,
        "weights_file":"greennet_cifar.pth",
        "mean":(0.4914,0.4822,0.4465),"std":(0.2023,0.1994,0.2010),
        "normalize":True,
        "classes":["Airplane","Automobile","Bird","Cat","Deer",
                   "Dog","Frog","Horse","Ship","Truck"],
        "co2_greennet":0.008850,"co2_mobilenet":0.010572,
        "emoji":"🖼️","desc":"Natural object recognition · 32×32 RGB",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model(dataset_name: str):
    cfg   = DATASET_CONFIG[dataset_name]
    model = GreenNet(10, cfg["in_channels"], cfg["base_channels"])
    model.eval()
    app_dir = os.path.dirname(os.path.abspath(__file__))
    wp = os.path.join(app_dir, cfg["weights_file"])
    if not os.path.exists(wp):
        return model, f"Weight file `{cfg['weights_file']}` not found — running with random weights for demo."
    try:
        state = torch.load(wp, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
    except Exception as e:
        return model, f"Error loading weights: {e}"
    return model, None


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(pil_img: Image.Image, cfg: dict) -> torch.Tensor:
    size = cfg["img_size"]
    pil  = pil_img.convert("L") if cfg["in_channels"]==1 else pil_img.convert("RGB")
    transforms_list = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ]
    if cfg.get("normalize", True):
        transforms_list.append(transforms.Normalize(cfg["mean"], cfg["std"]))
    if cfg.get("raw_scale", None) is not None:
        transforms_list.append(transforms.Lambda(lambda x: x * cfg["raw_scale"]))
    tf = transforms.Compose(transforms_list)
    return tf(pil).unsqueeze(0)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model, tensor):
    model.eval()
    with torch.no_grad():
        for _ in range(3): model(tensor)
        t0 = time.perf_counter()
        logits = model(tensor)
        t1 = time.perf_counter()
    probs      = F.softmax(logits, dim=1).squeeze().detach().numpy()
    pred_class = int(np.argmax(probs))
    return probs, pred_class, (t1-t0)*1000


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def make_chart(probs, class_names, pred_class):
    order = np.argsort(probs)
    sorted_probs = probs[order]
    sorted_names = [class_names[i] for i in order]

    colors = ["#22c55e" if i == pred_class else "rgba(148,163,184,.22)" for i in order]
    bcolors = ["#86efac" if i == pred_class else "rgba(148,163,184,.16)" for i in order]

    fig = go.Figure(go.Bar(
        x=sorted_probs,
        y=sorted_names,
        orientation="h",
        marker=dict(color=colors, line=dict(color=bcolors, width=1.2)),
        text=[f"{p*100:.1f}%" for p in sorted_probs],
        textposition="outside",
        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#cbd5e1"),
        hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#ecfdf5", size=12),
        xaxis=dict(
            range=[0, min(1.0, max(float(max(probs))*1.25, .10))],
            showgrid=True,
            gridcolor="rgba(148,163,184,.10)",
            tickformat=".0%",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#94a3b8"),
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family="Inter", size=12, color="#e2e8f0"),
        ),
        margin=dict(l=8, r=70, t=8, b=8),
        height=350,
        showlegend=False,
        bargap=0.34,
    )
    return fig


def make_confidence_gauge(confidence):
    value = float(confidence) * 100.0
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(suffix="%", font=dict(size=34, family="Inter", color="#ecfdf5")),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=0, tickcolor="rgba(0,0,0,0)"),
            bar=dict(color="#4ade80", thickness=.28),
            bgcolor="rgba(15,23,42,.28)",
            borderwidth=0,
            steps=[
                dict(range=[0, 50], color="rgba(251,113,133,.20)"),
                dict(range=[50, 80], color="rgba(245,158,11,.18)"),
                dict(range=[80, 100], color="rgba(34,197,94,.22)"),
            ],
            threshold=dict(line=dict(color="#a3e635", width=3), thickness=.75, value=value),
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=0, b=0),
        height=228,
    )
    return fig


def make_co2_comparison_chart(cfg):
    gn, mob = cfg["co2_greennet"] * 1000, cfg["co2_mobilenet"] * 1000
    fig = go.Figure(go.Bar(
        x=["GreenNet", "MobileNetV2"],
        y=[gn, mob],
        marker=dict(
            color=["#22c55e", "rgba(148,163,184,.28)"],
            line=dict(color=["#86efac", "rgba(148,163,184,.26)"], width=1.2),
        ),
        text=[f"{gn:.3f} g", f"{mob:.3f} g"],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>%{y:.4f} g CO2<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#ecfdf5", size=12),
        yaxis=dict(
            title="g CO2",
            gridcolor="rgba(148,163,184,.10)",
            zeroline=False,
            tickfont=dict(color="#94a3b8", family="JetBrains Mono, monospace", size=10),
        ),
        xaxis=dict(tickfont=dict(color="#cbd5e1", family="Inter", size=12)),
        margin=dict(l=10, r=10, t=6, b=10),
        height=260,
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CO2 SECTION + UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def render_co2(cfg):
    gn, mob = cfg["co2_greennet"], cfg["co2_mobilenet"]
    saved = mob - gn
    pct = (saved / mob) * 100
    gn_pct = (gn / mob) * 100

    st.markdown('<div class="section-label">Carbon Footprint</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="glass-soft" style="padding:18px;">
      <div class="co2-row">
        <span>GreenNet</span><span style="color:#86efac;">{gn*1000:.3f} g CO2</span>
      </div>
      <div class="co2-bar-bg"><div class="co2-bar-fill" style="width:{gn_pct:.1f}%;"></div></div>

      <div class="co2-row" style="margin-top:14px;">
        <span>MobileNetV2</span><span>{mob*1000:.3f} g CO2</span>
      </div>
      <div class="co2-bar-bg"><div style="height:100%; width:100%; border-radius:999px; background:rgba(148,163,184,.34);"></div></div>

      <div style="margin-top:16px; display:grid; grid-template-columns:1fr 1fr; gap:10px;">
        <div class="top-card">
          <span class="prob">CO2 REDUCTION</span>
          <span class="name" style="color:#86efac;">{pct:.1f}%</span>
        </div>
        <div class="top-card">
          <span class="prob">SAVED / RUN</span>
          <span class="name">{saved*1000:.3f} g</span>
        </div>
      </div>
      <div style="margin-top:12px; color:#94a3b8; font-size:12px; line-height:1.55;">
        CodeCarbon measurements from Kaggle T4 GPU training.
      </div>
    </div>
    """, unsafe_allow_html=True)


def section_label(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def render_metric(value, label, hint=""):
    hint_html = f'<span class="hint">{hint}</span>' if hint else ''
    st.markdown(f"""
    <div class="metric-badge">
      <span class="val">{value}</span>
      <span class="lbl">{label}</span>
      {hint_html}
    </div>
    """, unsafe_allow_html=True)


def render_pipeline(cfg):
    for stage, op, out in [
        ("Stage 1", "Conv3x3 -> BN -> ReLU6 -> MaxPool", f"{cfg['base_channels']} ch"),
        ("Stage 2", "Residual depthwise-separable block -> MaxPool", f"{cfg['base_channels']*2} ch"),
        ("Stage 3", "Residual depthwise-separable block", f"{cfg['base_channels']*3} ch"),
        ("Stage 4", "Residual DS block + Grad-CAM hook", f"{cfg['base_channels']*4} ch"),
        ("Head", "Global average pooling -> Dropout -> Linear", "10 classes"),
    ]:
        badge = "color:#86efac;" if "Grad-CAM" in op else ""
        st.markdown(f"""
        <div class="pipeline-step">
          <div class="stage">{stage}</div>
          <div class="op" style="{badge}">{op}</div>
          <div class="out">{out}</div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="name">GreenNet</div>
    </div>
    """, unsafe_allow_html=True)

    dataset_name = st.selectbox("Dataset", list(DATASET_CONFIG.keys()), index=0)
    cfg = DATASET_CONFIG[dataset_name]
    dsk = DS_KEY[dataset_name]

    st.markdown(f"""
    <div class="mini-code">
      <b>dataset</b>      = {dataset_name}<br>
      <b>input</b>        = {cfg['img_size']} x {cfg['img_size']} / {cfg['in_channels']}ch<br>
      <b>base_channels</b>= {cfg['base_channels']}<br>
      <b>weights</b>      = {cfg['weights_file']}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    img_source = st.radio(
        "Image Source",
        ["Upload an Image", "Try a Random Sample"],
        index=0,
    )

    with st.expander("Visualization Controls", expanded=True):
        show_gradcam = st.toggle("Show Grad-CAM", value=True)
        gradcam_alpha = st.slider("Heatmap Opacity", 0.2, 0.9, 0.5, 0.05) if show_gradcam else 0.5

    with st.expander("Demo Notes", expanded=False):
        st.markdown("""
        - Upload a sample image matching the selected dataset.
        - Random samples are synthetic noise, useful only for UI demonstration.
        - Add `.pth` files beside this app for real trained predictions.
        """)

    st.markdown("""
    <hr>
    <div style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#64748b;line-height:1.7;">
      Dept. of CSE · East West University<br>
      Dhaka, Bangladesh<br><br>
      Abrar Hossain Zahin
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("Loading GreenNet model..."):
    model, load_error = load_model(dataset_name)

total_params = model.count_params()
size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="glass hero">
  <div class="hero-grid">
    <div>
      <div class="eyebrow"><span class="pulse-dot"></span> Interactive Inference + Explainable AI</div>
      <h1>GreenNet <span>Research Dashboard</span></h1>
      <p>
        A professional demo interface for lightweight depthwise-separable CNN inference,
        Grad-CAM visual explanation, and green-AI efficiency comparison across MNIST,
        Fashion-MNIST, and CIFAR-10.
      </p>
      <div class="tag-row">
        <span class="chip">Dataset <strong>{dataset_name}</strong></span>
        <span class="chip">Input <strong>{cfg['img_size']}x{cfg['img_size']}</strong></span>
        <span class="chip">Backbone <strong>DSC-CNN</strong></span>
        <span class="chip">Explainability <strong>Grad-CAM</strong></span>
        <span class="chip">Objective <strong>Green AI</strong></span>
      </div>
    </div>
    <div class="hero-side">
      <div class="orb"></div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px;">
        <div class="top-card"><span class="prob">DATASET</span><span class="name">{cfg['emoji']} {dataset_name}</span></div>
        <div class="top-card"><span class="prob">MODEL</span><span class="name">{total_params:,}</span></div>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.markdown(f'<div class="warn-box">Warning: {load_error}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TOP METRICS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="metric-grid">
  <div class="metric-badge">
    <span class="val">{total_params:,}</span>
    <span class="lbl">Trainable Parameters</span>
    <span class="hint">Compact DSC backbone</span>
  </div>
  <div class="metric-badge">
    <span class="val">{size_mb:.3f} MB</span>
    <span class="lbl">Model Size</span>
    <span class="hint">CPU-friendly demo</span>
  </div>
  <div class="metric-badge">
    <span class="val">{cfg['base_channels']}</span>
    <span class="lbl">Base Channels</span>
    <span class="hint">{cfg['in_channels']} input channel(s)</span>
  </div>
  <div class="metric-badge">
    <span class="val">4</span>
    <span class="lbl">DSC Stages</span>
    <span class="hint">Residual + ReLU6</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

tab_infer, tab_profile, tab_green = st.tabs(["Inference Studio", "Model Profile", "Green AI & Paper Notes"])

with tab_infer:
    left, right = st.columns([0.92, 1.55], gap="large")

    with left:
        st.markdown('<div class="glass panel">', unsafe_allow_html=True)
        section_label("Input Console")

        pil_img = None
        if img_source == "Upload an Image":
            uploaded = st.file_uploader(
                "Drop image here",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
                label_visibility="collapsed",
            )
            if uploaded:
                pil_img = Image.open(uploaded)
        else:
            st.markdown("""
            <div style="color:#94a3b8;font-size:13px;line-height:1.6;margin-bottom:12px;">
              Generate a synthetic sample to demonstrate the interface flow. For meaningful
              predictions, upload a real dataset-like image and trained weights.
            </div>
            """, unsafe_allow_html=True)
            if st.button("Generate Random Sample"):
                size = cfg["img_size"]
                if cfg["in_channels"] == 1:
                    arr = np.random.randint(0, 256, (size, size), dtype=np.uint8)
                    st.session_state["rimg"] = Image.fromarray(arr, "L")
                else:
                    arr = np.random.randint(70, 210, (size, size, 3), dtype=np.uint8)
                    st.session_state["rimg"] = Image.fromarray(arr, "RGB")
            if "rimg" in st.session_state:
                pil_img = st.session_state["rimg"]

        if pil_img is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            section_label("Preview")
            disp = pil_img.convert("L") if cfg["in_channels"] == 1 else pil_img.convert("RGB")
            disp = disp.resize((cfg["img_size"] * 7, cfg["img_size"] * 7), Image.NEAREST)
            st.image(
              disp,
              caption=f"{cfg['img_size']}x{cfg['img_size']} · {'Grayscale' if cfg['in_channels']==1 else 'RGB'}",
              width=260,
            )
        else:
            st.markdown("""
            <div class="placeholder" style="min-height:285px;">
              <div class="icon">+</div>
              <h3>Ready for an image</h3>
              <p>Upload a sample or generate a synthetic input from the sidebar selection.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass panel">', unsafe_allow_html=True)
        render_co2(cfg)
        st.plotly_chart(make_co2_comparison_chart(cfg), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        if pil_img is not None:
            try:
                tensor = preprocess(pil_img, cfg)
                probs, pred_class, latency_ms = run_inference(model, tensor)
                pred_label = cfg["classes"][pred_class]
                confidence = probs[pred_class]

                st.markdown('<div class="glass panel">', unsafe_allow_html=True)
                section_label("Prediction Summary")

                pcol1, pcol2 = st.columns([1.3, .8], gap="large")
                with pcol1:
                    st.markdown(f"""
                    <div class="prediction-card">
                      <div class="label">Top-1 prediction</div>
                      <div class="class">{pred_label}</div>
                      <div class="conf">{confidence*100:.2f}% confidence · {latency_ms:.2f} ms CPU latency</div>
                    </div>
                    """, unsafe_allow_html=True)
                with pcol2:
                    st.plotly_chart(make_confidence_gauge(confidence), use_container_width=True, config={"displayModeBar": False})

                m1, m2, m3 = st.columns(3)
                with m1:
                    render_metric(f"{latency_ms:.2f} ms", "Inference Latency", "Measured on CPU")
                with m2:
                    render_metric(f"{confidence*100:.1f}%", "Top-1 Confidence", "Softmax probability")
                with m3:
                    entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
                    render_metric(f"{entropy:.2f}", "Prediction Entropy", "Lower = sharper")

                st.markdown("</div>", unsafe_allow_html=True)

                result_tab1, result_tab2, result_tab3 = st.tabs(["Grad-CAM", "Probabilities", "Top-3"])

                with result_tab1:
                    st.markdown('<div class="glass panel">', unsafe_allow_html=True)
                    if show_gradcam:
                        section_label("Attention Heatmap")
                        with st.spinner("Computing Grad-CAM attention map..."):
                            cam, gc_pred, gc_conf = get_gradcam_map(model, tensor.clone(), pred_class)

                        fig_gc = render_gradcam_figure(
                            tensor, cam, gc_pred, gc_conf,
                            cfg["classes"], cfg, dsk, alpha=gradcam_alpha
                        )

                        buf = io.BytesIO()
                        fig_gc.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#020617")
                        buf.seek(0)
                        plt.close(fig_gc)

                        st.image(buf)
                        st.markdown(f"""
                        <div class="gradcam-caption">
                          Target layer: <code>stage4.dsblock.pw</code> · opacity {gradcam_alpha:.2f}
                          · predicted <b style="color:#86efac;">{cfg['classes'][gc_pred]}</b> ({gc_conf*100:.1f}%)
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.info("Grad-CAM is disabled in the sidebar.")
                    st.markdown("</div>", unsafe_allow_html=True)

                with result_tab2:
                    st.markdown('<div class="glass panel">', unsafe_allow_html=True)
                    section_label("Class Probability Distribution")
                    st.plotly_chart(make_chart(probs, cfg["classes"], pred_class), use_container_width=True, config={"displayModeBar": False})
                    st.markdown("</div>", unsafe_allow_html=True)

                with result_tab3:
                    st.markdown('<div class="glass panel">', unsafe_allow_html=True)
                    section_label("Top-3 Predictions")
                    top3 = [(cfg["classes"][i], probs[i]) for i in np.argsort(probs)[::-1][:3]]
                    c1, c2, c3 = st.columns(3)
                    for col, (cls, prob), medal in zip([c1, c2, c3], top3, ["1", "2", "3"]):
                        with col:
                            st.markdown(f"""
                            <div class="top-card">
                              <div class="medal">#{medal}</div>
                              <span class="name">{cls}</span>
                              <span class="prob">{prob*100:.2f}% probability</span>
                            </div>
                            """, unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error during inference: {e}")
        else:
            st.markdown("""
            <div class="glass panel">
              <div class="placeholder">
                <div class="icon">🌿</div>
                <h3>Inference results will appear here</h3>
                <p>
                  After an image is provided, this panel becomes a complete result dashboard:
                  prediction, confidence gauge, Grad-CAM map, probability chart, latency, and top-3 classes.
                </p>
              </div>
            </div>
            """, unsafe_allow_html=True)


with tab_profile:
    col_a, col_b = st.columns([1, 1], gap="large")

    with col_a:
        st.markdown('<div class="glass panel">', unsafe_allow_html=True)
        section_label("Architecture Pipeline")
        render_pipeline(cfg)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="glass panel">', unsafe_allow_html=True)
        section_label("Model Configuration")
        st.markdown(f"""
        <div class="mini-code">
          <b>num_classes</b>   = 10<br>
          <b>in_channels</b>   = {cfg['in_channels']}<br>
          <b>base_channels</b> = {cfg['base_channels']}<br>
          <b>image_size</b>    = {cfg['img_size']} x {cfg['img_size']}<br>
          <b>weights_file</b>  = {cfg['weights_file']}<br>
          <b>parameters</b>    = {total_params:,}<br>
          <b>size_mb</b>       = {size_mb:.4f}
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        **Design principles**
        - Depthwise-separable convolutions reduce computation versus standard convolution.
        - Residual skip connections stabilize feature learning.
        - ReLU6 activations are friendly for quantization.
        - Global Average Pooling keeps the classifier head lightweight.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass panel">', unsafe_allow_html=True)
    section_label("Grad-CAM Target")
    st.code("model.stage4.dsblock.pw  # Last pointwise 1x1 convolution before global average pooling", language="python")
    st.markdown("""
    This layer is a practical target because it keeps spatial information while carrying high-level class evidence.
    """)
    st.markdown("</div>", unsafe_allow_html=True)


with tab_green:
    g1, g2 = st.columns([1.05, .95], gap="large")

    with g1:
        st.markdown('<div class="glass panel">', unsafe_allow_html=True)
        section_label("Green Score Definition")
        st.markdown(r"""
        $$
        	ext{GreenScore} =
        rac{	ext{Accuracy}}
        {(	ext{CO}_2 	imes 	ext{Size} 	imes 	ext{Latency})^{1/3}}
        $$
        """)
        st.markdown("""
        GreenNet emphasizes efficient inference, compact parameterization, and lower estimated training emissions.
        The dashboard surfaces these dimensions together so the demo reads like a complete research artifact rather
        than only a classifier UI.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Export weights from Kaggle notebook", expanded=False):
            st.code("""# Add at the end of your Kaggle notebook and run
torch.save(custom_mnist.state_dict(),   'greennet_mnist.pth')
torch.save(custom_fashion.state_dict(), 'greennet_fashion.pth')
torch.save(custom_cifar.state_dict(),   'greennet_cifar.pth')
print("Download from Kaggle Output panel")""", language="python")
            st.markdown("Place all three `.pth` files in the same folder as this Streamlit app.")

    with g2:
        st.markdown('<div class="glass panel">', unsafe_allow_html=True)
        render_co2(cfg)
        st.plotly_chart(make_co2_comparison_chart(cfg), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("About this demo", expanded=False):
        st.markdown("""
        **GreenNet: An Efficient DSC-based Architecture for Multi-Dataset Classification**  
        Dept. of CSE, East West University, Dhaka, Bangladesh.

        This Streamlit app is structured for live demonstration: select a dataset, load the corresponding
        trained weights, upload an image, and inspect the prediction with Grad-CAM.
        """)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<hr style="border-color:rgba(148,163,184,.12); margin:30px 0 14px;">
<div style="display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap;
            font-family:'JetBrains Mono',monospace;font-size:10px;color:#64748b;padding-bottom:8px;">
  <div>GreenNet Research Dashboard · Interactive inference · Grad-CAM · Green AI</div>
  <div>GreenScore = Accuracy / (CO2 x Size x Latency)^(1/3)</div>
</div>
""", unsafe_allow_html=True)
