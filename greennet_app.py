"""
GreenNet: Interactive Inference Demo
Author: Abrar Hossain Zahin
Research Paper: "GreenNet: An Efficient DSC-Based Architecture for Multi-Dataset Classification"
Dept. of CSE, East West University, Dhaka, Bangladesh
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import os
import io
import random
from PIL import Image
import plotly.graph_objects as go
from torchvision import transforms

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG — must be first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GreenNet Demo",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — Scientific / refined dark theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Lora:ital,wght@0,400;0,600;1,400&family=DM+Sans:wght@300;400;500;600&display=swap');

  :root {
    --bg:         #0d1117;
    --surface:    #161b22;
    --surface2:   #1c2128;
    --border:     #30363d;
    --green:      #2ea043;
    --green-dim:  #1a5c2a;
    --green-glow: #3fb950;
    --gold:       #d29922;
    --text:       #e6edf3;
    --muted:      #7d8590;
    --accent:     #58a6ff;
    --red:        #f85149;
  }

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
  }

  /* Hide Streamlit default elements */
  #MainMenu, footer, header { visibility: hidden; }
  .stDeployButton { display: none; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
  }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stRadio label {
    color: var(--muted) !important;
    font-size: 11px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'DM Mono', monospace !important;
  }

  /* Main container */
  .main .block-container {
    padding: 1.5rem 2rem 2rem;
    max-width: 1400px;
  }

  /* Cards */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }
  .card-green {
    background: var(--surface);
    border: 1px solid var(--green-dim);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }

  /* Metric badges */
  .metric-row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin: 16px 0;
  }
  .metric-badge {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px 18px;
    flex: 1;
    min-width: 120px;
    text-align: center;
  }
  .metric-badge .val {
    font-family: 'DM Mono', monospace;
    font-size: 22px;
    font-weight: 500;
    color: var(--green-glow);
    display: block;
    line-height: 1.2;
  }
  .metric-badge .lbl {
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-family: 'DM Mono', monospace;
    margin-top: 4px;
  }

  /* Header */
  .hero-title {
    font-family: 'Lora', serif;
    font-size: 28px;
    font-weight: 600;
    color: var(--text);
    margin: 0 0 4px 0;
    line-height: 1.3;
  }
  .hero-sub {
    font-size: 13px;
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.04em;
    margin: 0 0 24px 0;
  }
  .green-tag {
    display: inline-block;
    background: var(--green-dim);
    color: var(--green-glow);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    padding: 2px 8px;
    border-radius: 4px;
    letter-spacing: 0.08em;
    margin-right: 6px;
  }

  /* Section labels */
  .section-label {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
  }

  /* Prediction result */
  .pred-box {
    background: linear-gradient(135deg, var(--green-dim) 0%, #0d2818 100%);
    border: 1px solid var(--green);
    border-radius: 8px;
    padding: 20px 24px;
    text-align: center;
    margin: 16px 0;
  }
  .pred-class {
    font-family: 'Lora', serif;
    font-size: 32px;
    font-weight: 600;
    color: var(--green-glow);
  }
  .pred-conf {
    font-family: 'DM Mono', monospace;
    font-size: 14px;
    color: var(--muted);
    margin-top: 4px;
  }

  /* CO2 comparison bar */
  .co2-bar-bg {
    background: var(--surface2);
    border-radius: 4px;
    height: 8px;
    margin: 6px 0 2px;
    overflow: hidden;
  }
  .co2-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.8s ease;
  }

  /* Warning / error */
  .warn-box {
    background: #2d1b00;
    border: 1px solid var(--gold);
    border-radius: 6px;
    padding: 12px 16px;
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    color: var(--gold);
  }

  /* Upload area */
  [data-testid="stFileUploader"] {
    border: 1px dashed var(--border) !important;
    border-radius: 8px;
    background: var(--surface2);
  }

  /* Buttons */
  .stButton > button {
    background: var(--green-dim);
    color: var(--green-glow);
    border: 1px solid var(--green);
    border-radius: 6px;
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.06em;
    padding: 8px 16px;
    width: 100%;
    transition: all 0.2s ease;
  }
  .stButton > button:hover {
    background: var(--green);
    color: #fff;
    border-color: var(--green-glow);
  }

  /* Select box */
  .stSelectbox > div > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace;
    font-size: 13px;
  }

  /* Divider */
  hr { border-color: var(--border); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# GREENNET ARCHITECTURE — defined at top as required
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
        c1, c2 = base_channels, base_channels * 2
        c3, c4 = base_channels * 3, base_channels * 4

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1), nn.ReLU6(inplace=True), nn.MaxPool2d(2, 2)
        )
        self.stage2 = nn.Sequential(ResidualDSBlock(c1, c2), nn.MaxPool2d(2, 2))
        self.stage3 = ResidualDSBlock(c2, c3)
        self.stage4 = ResidualDSBlock(c3, c4)
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.drop   = nn.Dropout(0.2)
        self.fc     = nn.Linear(c4, num_classes)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.drop(x)
        return self.fc(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

DATASET_CONFIG = {
    "MNIST": {
        "in_channels":   1,
        "base_channels": 16,
        "img_size":      28,
        "weights_file":  "greennet_mnist.pth",
        "mean":          (0.1307,),
        "std":           (0.3081,),
        "classes":       [str(i) for i in range(10)],
        "co2_greennet":  0.000637,   # kg — from Kaggle CodeCarbon logs
        "co2_mobilenet": 0.001821,
        "emoji":         "🔢",
        "desc":          "Handwritten digit recognition · 28×28 grayscale",
    },
    "Fashion-MNIST": {
        "in_channels":   1,
        "base_channels": 16,
        "img_size":      28,
        "weights_file":  "greennet_fashion.pth",
        "mean":          (0.2860,),
        "std":           (0.3530,),
        "classes":       ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal",  "Shirt",   "Sneaker",  "Bag",   "Ankle boot"],
        "co2_greennet":  0.000850,
        "co2_mobilenet": 0.002100,
        "emoji":         "👗",
        "desc":          "Clothing article recognition · 28×28 grayscale",
    },
    "CIFAR-10": {
        "in_channels":   3,
        "base_channels": 64,
        "img_size":      32,
        "weights_file":  "greennet_cifar.pth",
        "mean":          (0.4914, 0.4822, 0.4465),
        "std":           (0.2023, 0.1994, 0.2010),
        "classes":       ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"],
        "co2_greennet":  0.008850,
        "co2_mobilenet": 0.010572,
        "emoji":         "🖼️",
        "desc":          "Natural object recognition · 32×32 RGB",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING — cached with st.cache_resource
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model(dataset_name: str):
    """
    Load GreenNet with correct config for the selected dataset.
    Returns (model, error_message). error_message is None on success.
    """
    cfg   = DATASET_CONFIG[dataset_name]
    model = GreenNet(
        num_classes=10,
        in_channels=cfg["in_channels"],
        base_channels=cfg["base_channels"],
    )
    model.eval()

    weights_path = cfg["weights_file"]
    if not os.path.exists(weights_path):
        return model, (
            f"Weight file `{weights_path}` not found. "
            f"Place it in the same directory as this app. "
            f"Running with random weights for demo purposes."
        )

    try:
        state = torch.load(weights_path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
    except Exception as e:
        return model, f"Error loading weights: {e}. Running with random weights."

    return model, None


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING — exact match to training pipeline
# ─────────────────────────────────────────────────────────────────────────────

def get_transform(dataset_name: str):
    cfg  = DATASET_CONFIG[dataset_name]
    size = cfg["img_size"]
    mean = cfg["mean"]
    std  = cfg["std"]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def preprocess_image(pil_img: Image.Image, dataset_name: str) -> torch.Tensor:
    cfg = DATASET_CONFIG[dataset_name]
    if cfg["in_channels"] == 1:
        pil_img = pil_img.convert("L")
    else:
        pil_img = pil_img.convert("RGB")
    transform = get_transform(dataset_name)
    return transform(pil_img).unsqueeze(0)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model: nn.Module, tensor: torch.Tensor):
    """Returns (probs, pred_class, latency_ms)."""
    model.eval()
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            _ = model(tensor)
        # Timed pass
        t0     = time.perf_counter()
        logits = model(tensor)
        t1     = time.perf_counter()

    probs      = F.softmax(logits, dim=1).squeeze().numpy()
    pred_class = int(np.argmax(probs))
    latency_ms = (t1 - t0) * 1000
    return probs, pred_class, latency_ms


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY BAR CHART — horizontal, scientific theme
# ─────────────────────────────────────────────────────────────────────────────

def make_prob_chart(probs: np.ndarray, class_names: list, pred_class: int):
    colors = [
        "#2ea043" if i == pred_class else "#21262d"
        for i in range(len(class_names))
    ]
    border_colors = [
        "#3fb950" if i == pred_class else "#30363d"
        for i in range(len(class_names))
    ]

    fig = go.Figure(go.Bar(
        x=probs,
        y=class_names,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color=border_colors, width=1),
        ),
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="outside",
        textfont=dict(family="DM Mono, monospace", size=10, color="#7d8590"),
        hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        font=dict(family="DM Sans, sans-serif", color="#e6edf3", size=12),
        xaxis=dict(
            range=[0, min(1.0, max(probs) * 1.35)],
            showgrid=True,
            gridcolor="#21262d",
            gridwidth=1,
            tickformat=".0%",
            tickfont=dict(family="DM Mono, monospace", size=10, color="#7d8590"),
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family="DM Sans, sans-serif", size=12, color="#e6edf3"),
            autorange="reversed",
        ),
        margin=dict(l=10, r=60, t=10, b=10),
        height=320,
        showlegend=False,
        bargap=0.25,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CO2 COMPARISON WIDGET
# ─────────────────────────────────────────────────────────────────────────────

def render_co2_section(dataset_name: str):
    cfg = DATASET_CONFIG[dataset_name]
    gn  = cfg["co2_greennet"]
    mob = cfg["co2_mobilenet"]
    saved   = mob - gn
    pct     = (saved / mob) * 100
    gn_pct  = (gn  / mob) * 100
    mob_pct = 100.0

    st.markdown('<div class="section-label">Carbon Footprint Comparison</div>',
                unsafe_allow_html=True)

    st.markdown(f"""
    <div style="margin-bottom:14px;">
      <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
        <span style="font-family:'DM Mono',monospace;font-size:11px;color:#3fb950;">
          🌿 GreenNet
        </span>
        <span style="font-family:'DM Mono',monospace;font-size:11px;color:#3fb950;">
          {gn*1000:.3f} g CO₂
        </span>
      </div>
      <div class="co2-bar-bg">
        <div class="co2-bar-fill"
             style="width:{gn_pct:.1f}%;background:#2ea043;"></div>
      </div>

      <div style="display:flex;justify-content:space-between;margin-top:10px;margin-bottom:4px;">
        <span style="font-family:'DM Mono',monospace;font-size:11px;color:#7d8590;">
          MobileNetV2
        </span>
        <span style="font-family:'DM Mono',monospace;font-size:11px;color:#7d8590;">
          {mob*1000:.3f} g CO₂
        </span>
      </div>
      <div class="co2-bar-bg">
        <div class="co2-bar-fill"
             style="width:{mob_pct:.1f}%;background:#30363d;"></div>
      </div>

      <div style="margin-top:14px;padding:10px 14px;background:#0d2818;
                  border:1px solid #1a5c2a;border-radius:6px;text-align:center;">
        <span style="font-family:'DM Mono',monospace;font-size:18px;
                     color:#3fb950;font-weight:500;">
          {pct:.1f}% less CO₂
        </span>
        <div style="font-size:10px;color:#7d8590;margin-top:2px;
                    font-family:'DM Mono',monospace;">
          GreenNet saves {saved*1000:.3f} g CO₂ vs MobileNetV2
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Source: CodeCarbon measurements from Kaggle T4 GPU training runs.")


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM SAMPLE GENERATOR — creates synthetic test images
# ─────────────────────────────────────────────────────────────────────────────

def make_random_sample(dataset_name: str) -> Image.Image:
    """Generate a plausible random sample image for demo."""
    cfg  = DATASET_CONFIG[dataset_name]
    size = cfg["img_size"]
    ch   = cfg["in_channels"]

    if ch == 1:
        # Grayscale noise with structure
        arr = np.random.randint(0, 256, (size, size), dtype=np.uint8)
        arr = (arr.astype(float) * 0.3 + 128 * 0.7).astype(np.uint8)
        return Image.fromarray(arr, mode="L")
    else:
        arr = np.random.randint(100, 200, (size, size, 3), dtype=np.uint8)
        return Image.fromarray(arr, mode="RGB")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 8px;">
      <div style="font-family:'Lora',serif;font-size:20px;
                  font-weight:600;color:#e6edf3;line-height:1.2;">
        🌿 GreenNet
      </div>
      <div style="font-family:'DM Mono',monospace;font-size:10px;
                  color:#7d8590;margin-top:4px;letter-spacing:0.06em;">
        INTERACTIVE INFERENCE DEMO
      </div>
    </div>
    <hr style="border-color:#30363d;margin:0 0 16px;">
    """, unsafe_allow_html=True)

    dataset_name = st.selectbox(
        "Select Dataset",
        list(DATASET_CONFIG.keys()),
        index=0,
    )

    cfg = DATASET_CONFIG[dataset_name]

    st.markdown(f"""
    <div style="background:#161b22;border:1px solid #30363d;border-radius:6px;
                padding:12px 14px;margin:12px 0;">
      <div style="font-family:'DM Mono',monospace;font-size:10px;
                  color:#7d8590;text-transform:uppercase;letter-spacing:0.08em;
                  margin-bottom:8px;">Model Config</div>
      <div style="font-family:'DM Mono',monospace;font-size:11px;
                  color:#e6edf3;line-height:2.0;">
        in_channels &nbsp;= {cfg['in_channels']}<br>
        base_channels = {cfg['base_channels']}<br>
        img_size &nbsp;&nbsp;&nbsp;&nbsp;= {cfg['img_size']}×{cfg['img_size']}<br>
        weights &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;= {cfg['weights_file']}
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-family:'DM Mono',monospace;font-size:10px;
                color:#7d8590;text-transform:uppercase;letter-spacing:0.08em;
                margin:16px 0 8px;">Image Source</div>
    """, unsafe_allow_html=True)

    img_source = st.radio(
        "Image Source",
        ["Upload an Image", "Try a Random Sample"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#30363d;margin:16px 0;'>",
                unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'DM Mono',monospace;font-size:9px;color:#7d8590;
                line-height:1.7;">
      Dept. of CSE<br>
      East West University<br>
      Dhaka, Bangladesh<br><br>
      Abrar Hossain Zahin
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("Loading GreenNet..."):
    model, load_error = load_model(dataset_name)

total_params = model.count_params()


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div style="margin-bottom:24px;">
  <div class="hero-title">GreenNet Inference</div>
  <div class="hero-sub">
    {cfg['emoji']} {dataset_name} · {cfg['desc']}
  </div>
  <span class="green-tag">DSC-CNN</span>
  <span class="green-tag">Residual</span>
  <span class="green-tag">base_ch={cfg['base_channels']}</span>
  <span class="green-tag">Green AI</span>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.markdown(f'<div class="warn-box">⚠️  {load_error}</div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LAYOUT — two columns
# ─────────────────────────────────────────────────────────────────────────────

col_left, col_right = st.columns([1, 1.6], gap="large")

# ── LEFT COLUMN: Image input + Sustainability ─────────────────────────────────
with col_left:

    pil_img = None

    # ── Image source ──────────────────────────────────────────────────────────
    if img_source == "Upload an Image":
        st.markdown('<div class="section-label">Upload Image</div>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop image here",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded)

    else:
        st.markdown('<div class="section-label">Random Sample</div>',
                    unsafe_allow_html=True)
        if st.button("🎲  Generate Random Sample"):
            st.session_state["random_img"] = make_random_sample(dataset_name)

        if "random_img" in st.session_state:
            pil_img = st.session_state["random_img"]

    # ── Display image ─────────────────────────────────────────────────────────
    if pil_img is not None:
        st.markdown('<div class="section-label">Input Image</div>',
                    unsafe_allow_html=True)

        display_img = pil_img.copy()
        if cfg["in_channels"] == 1:
            display_img = display_img.convert("L")
        else:
            display_img = display_img.convert("RGB")

        # Show at fixed display size
        display_img_resized = display_img.resize(
            (cfg["img_size"] * 6, cfg["img_size"] * 6),
            Image.NEAREST if cfg["img_size"] <= 32 else Image.LANCZOS
        )
        st.image(display_img_resized,
                 caption=f"{cfg['img_size']}×{cfg['img_size']} px · "
                         f"{'Grayscale' if cfg['in_channels']==1 else 'RGB'}",
                 use_container_width=False,
                 width=200)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Sustainability card ───────────────────────────────────────────────────
    st.markdown('<div class="card-green">', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Lora',serif;font-size:15px;font-weight:600;
                color:#3fb950;margin-bottom:14px;">
      🌱 Sustainability &amp; Efficiency
    </div>
    """, unsafe_allow_html=True)

    render_co2_section(dataset_name)

    st.markdown("</div>", unsafe_allow_html=True)


# ── RIGHT COLUMN: Metrics + Results + Chart ───────────────────────────────────
with col_right:

    # ── Model metrics bar ─────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Model Statistics</div>',
                unsafe_allow_html=True)

    # Compute size
    param_bytes  = sum(p.numel() * p.element_size()
                       for p in model.parameters())
    size_mb      = param_bytes / 1e6

    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-badge">
        <span class="val">{total_params:,}</span>
        <span class="lbl">Parameters</span>
      </div>
      <div class="metric-badge">
        <span class="val">{size_mb:.3f}</span>
        <span class="lbl">Size (MB)</span>
      </div>
      <div class="metric-badge">
        <span class="val">{cfg['base_channels']}</span>
        <span class="lbl">Base Channels</span>
      </div>
      <div class="metric-badge">
        <span class="val">4</span>
        <span class="lbl">DSC Stages</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Inference ─────────────────────────────────────────────────────────────
    if pil_img is not None:
        try:
            tensor = preprocess_image(pil_img, dataset_name)
            probs, pred_class, latency_ms = run_inference(model, tensor)
            pred_label = cfg["classes"][pred_class]
            confidence = probs[pred_class]

            # Prediction result box
            st.markdown(f"""
            <div class="pred-box">
              <div style="font-family:'DM Mono',monospace;font-size:10px;
                          color:#3fb950;text-transform:uppercase;
                          letter-spacing:0.1em;margin-bottom:6px;">Prediction</div>
              <div class="pred-class">{pred_label}</div>
              <div class="pred-conf">{confidence*100:.2f}% confidence</div>
            </div>
            """, unsafe_allow_html=True)

            # Latency badge
            st.markdown(f"""
            <div style="display:flex;gap:10px;margin:12px 0;">
              <div class="metric-badge" style="flex:1;">
                <span class="val" style="font-size:20px;">{latency_ms:.2f} ms</span>
                <span class="lbl">Inference Latency (CPU)</span>
              </div>
              <div class="metric-badge" style="flex:1;">
                <span class="val" style="font-size:20px;">
                  {confidence*100:.1f}%
                </span>
                <span class="lbl">Top-1 Confidence</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Probability chart
            st.markdown('<div class="section-label">Class Probabilities</div>',
                        unsafe_allow_html=True)
            fig = make_prob_chart(probs, cfg["classes"], pred_class)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

            # Top-3 summary
            top3_idx   = np.argsort(probs)[::-1][:3]
            top3_items = [(cfg["classes"][i], probs[i]) for i in top3_idx]

            st.markdown('<div class="section-label">Top-3 Predictions</div>',
                        unsafe_allow_html=True)
            cols = st.columns(3)
            medals = ["🥇", "🥈", "🥉"]
            for i, (col, (cls, prob)) in enumerate(zip(cols, top3_items)):
                with col:
                    st.markdown(f"""
                    <div class="metric-badge">
                      <span style="font-size:18px;">{medals[i]}</span>
                      <span class="val" style="font-size:14px;margin-top:4px;">
                        {cls}
                      </span>
                      <span class="lbl">{prob*100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Inference error: {e}")

    else:
        # Placeholder when no image
        st.markdown("""
        <div style="background:#161b22;border:1px dashed #30363d;
                    border-radius:8px;padding:60px 24px;text-align:center;
                    margin-top:8px;">
          <div style="font-size:32px;margin-bottom:12px;">🌿</div>
          <div style="font-family:'Lora',serif;font-size:16px;
                      color:#7d8590;margin-bottom:6px;">
            Awaiting input
          </div>
          <div style="font-family:'DM Mono',monospace;font-size:11px;
                      color:#484f58;">
            Upload an image or generate a random sample<br>
            to run GreenNet inference
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Architecture Overview</div>',
                    unsafe_allow_html=True)

        stages = [
            ("Stage 1", f"Conv3×3 → BN → ReLU6 → MaxPool",
             f"out: {cfg['base_channels']}ch"),
            ("Stage 2", f"ResidualDSBlock → MaxPool",
             f"out: {cfg['base_channels']*2}ch"),
            ("Stage 3", f"ResidualDSBlock",
             f"out: {cfg['base_channels']*3}ch"),
            ("Stage 4", f"ResidualDSBlock",
             f"out: {cfg['base_channels']*4}ch"),
            ("Head",    f"GAP → Dropout(0.2) → Linear",
             "out: 10"),
        ]
        for stage, op, out in stages:
            st.markdown(f"""
            <div style="display:flex;align-items:center;padding:7px 12px;
                        border-left:2px solid #2ea043;margin-bottom:6px;
                        background:#161b22;border-radius:0 4px 4px 0;">
              <div style="font-family:'DM Mono',monospace;font-size:10px;
                          color:#3fb950;width:60px;flex-shrink:0;">
                {stage}
              </div>
              <div style="font-family:'DM Mono',monospace;font-size:11px;
                          color:#e6edf3;flex:1;">
                {op}
              </div>
              <div style="font-family:'DM Mono',monospace;font-size:10px;
                          color:#7d8590;">
                {out}
              </div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<hr style="border-color:#21262d;margin:32px 0 16px;">
<div style="display:flex;justify-content:space-between;align-items:center;
            font-family:'DM Mono',monospace;font-size:10px;color:#484f58;
            padding-bottom:8px;">
  <div>
    GreenNet: An Efficient DSC-based Architecture for Multi-Dataset Classification
    · East West University, Dhaka, Bangladesh
  </div>
  <div>
    Green Score = Accuracy / (CO₂ × Size × Latency)^(1/3)
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ABOUT PANEL — Research paper details, Green Score explanation
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("📄  About this Research — GreenNet Architecture & Green Score"):
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown("""
        <div class="section-label">Architecture Design Principles</div>
        """, unsafe_allow_html=True)
        st.markdown("""
        **GreenNet** is a from-scratch lightweight CNN designed for sustainable AI
        on resource-constrained edge devices. Key design choices:

        - **Depthwise-separable convolutions** — reduce MACs by ~8–9× vs standard conv
        - **Residual skip connections** — prevent vanishing gradients in 4-stage network
        - **ReLU6 activations** — bounded to [0,6] for INT8 quantization friendliness
        - **Global Average Pooling** — replaces large FC layers, reduces parameters
        - **Scalable base_channels** — 16 (MNIST), 32 (Fashion), 64 (CIFAR-10)

        ```
        Stage 1 → Conv3×3 · BN · ReLU6 · MaxPool
        Stage 2 → ResidualDSBlock · MaxPool
        Stage 3 → ResidualDSBlock
        Stage 4 → ResidualDSBlock  ← Grad-CAM target layer
        Head    → GAP · Dropout(0.2) · Linear(c4→10)
        ```
        """)

    with col_b:
        st.markdown("""
        <div class="section-label">Green Score Metric (Formal Definition)</div>
        """, unsafe_allow_html=True)
        st.markdown(r"""
        The **Green Score** is a composite sustainability metric defined as:

        $$\text{GreenScore} = \frac{\text{Accuracy}}{(\text{CO}_2 \times \text{Size} \times \text{Latency})^{1/3}}$$

        where:
        - $\text{CO}_2$ = training emissions in kg (measured via CodeCarbon)
        - $\text{Size}$ = on-disk model size in MB
        - $\text{Latency}$ = single-image CPU inference time in ms

        **Interpretation**: Higher Green Score = more sustainable model.
        GreenNet achieves **7–20×** higher Green Score than pretrained baselines
        on MNIST and **2.4–3.9×** higher on CIFAR-10.
        """)

    st.markdown("""
    <div class="section-label">Dataset Benchmark Summary</div>
    """, unsafe_allow_html=True)

    benchmark_data = {
        "Dataset":       ["MNIST",   "Fashion-MNIST", "CIFAR-10"],
        "GreenNet Acc":  ["99.22%",  "91.46%",        "86.08%"],
        "MobileNetV2":   ["99.44%",  "94.38%",        "86.79%"],
        "Size":          ["0.076 MB","0.076 MB",       "0.734 MB"],
        "Params":        ["12,698",  "12,698",         "174,794"],
        "Green Score":   ["72.52",   "~85.0",          "8.83"],
    }
    st.table(benchmark_data)

    st.caption(
        "All results from Kaggle NVIDIA T4 GPU. "
        "CO₂ measured via CodeCarbon (offline mode, measure_power_secs=5). "
        "GMACs reported via ptflops (1 GMAC ≈ 2 GFLOPs)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# HOW TO EXPORT WEIGHTS — helper shown when weights are missing
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("💾  How to Export Model Weights from Your Kaggle Notebook"):
    st.markdown("""
    Add this cell **at the end of your Kaggle notebook** to save weights:

    ```python
    import torch

    # Save all three GreenNet variants
    torch.save(custom_mnist.state_dict(),   'greennet_mnist.pth')
    torch.save(custom_fashion.state_dict(), 'greennet_fashion.pth')
    torch.save(custom_cifar.state_dict(),   'greennet_cifar.pth')

    print("✅ Weights saved — download from Kaggle Output panel")
    ```

    Then place all three `.pth` files in the **same folder as `greennet_app.py`**.
    """)

