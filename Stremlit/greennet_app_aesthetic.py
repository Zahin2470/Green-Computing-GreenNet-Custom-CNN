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
    page_title="GreenNet Research App",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

  :root {
    --bg-0:#f4faf6;
    --bg-1:#eef6f1;
    --panel:rgba(255,255,255,.86);
    --panel-2:rgba(255,255,255,.70);
    --panel-3:rgba(220,252,231,.55);
    --stroke:rgba(15,23,42,.10);
    --stroke-strong:rgba(22,163,74,.32);
    --text:#0f172a;
    --muted:#475569;
    --muted-2:#64748b;
    --green:#16a34a;
    --green-2:#15803d;
    --green-soft:#22c55e;
    --cyan:#0284c7;
    --lime:#65a30d;
    --amber:#b45309;
    --red:#e11d48;
    --shadow:0 20px 54px rgba(15,23,42,.10);
    --radius:24px;
    --spring:cubic-bezier(.34, 1.56, .64, 1);
    --spring-soft:cubic-bezier(.22, 1.12, .36, 1);
    --font-display:'Sora', 'Inter', system-ui, sans-serif;
  }

  html, body, [class*="css"] {
    font-family:'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    background:
      radial-gradient(circle at 10% 0%, rgba(34,197,94,.10), transparent 34%),
      radial-gradient(circle at 88% 12%, rgba(2,132,199,.08), transparent 30%),
      linear-gradient(135deg, #f7fbf8 0%, #eef6f1 48%, #eef4f5 100%) !important;
    color:var(--text);
  }

  #MainMenu, footer, header {visibility:hidden;}
  .stDeployButton {display:none;}
  .main .block-container {
    padding:1.35rem 2rem 2rem;
    max-width:1480px;
    background-image:radial-gradient(circle, rgba(15,23,42,.035) 1px, transparent 1px);
    background-size:22px 22px;
  }

  [data-testid="stSidebar"] {
    background:
      linear-gradient(180deg, #ffffff, #f2faf5) !important;
    border-right:1px solid var(--stroke);
    animation:sidebarEdgeGlow 6s ease-in-out infinite;
  }
  @keyframes sidebarEdgeGlow {
    0%,100% { box-shadow:12px 0 32px rgba(15,23,42,.05), inset -2px 0 0 rgba(22,163,74,.12); }
    50%     { box-shadow:12px 0 42px rgba(34,197,94,.12), inset -2px 0 0 rgba(22,163,74,.38); }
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
  [data-testid="stSidebar"] .stRadio label,
  [data-testid="stSidebar"] .stRadio div,
  [data-testid="stSidebar"] .stRadio span {
    color:#15803d!important;
  }

  [data-testid="stFileUploader"] {
    border:1px dashed rgba(22,163,74,.38)!important;
    border-radius:20px!important;
    background:rgba(240,253,244,.65)!important;
    padding:.35rem!important;
  }

  div[data-testid="stImage"] img {
    border-radius:22px;
    border:1px solid var(--stroke);
    box-shadow:0 16px 40px rgba(15,23,42,.10);
  }

  .stButton>button {
    width:100%;
    border:1px solid rgba(22,163,74,.35);
    border-radius:16px;
    background:linear-gradient(135deg, rgba(34,197,94,.14), rgba(2,132,199,.08));
    color:#14532d;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
    font-weight:600;
    letter-spacing:.04em;
    padding:.82rem 1rem;
    transition:transform .45s var(--spring), box-shadow .35s var(--spring-soft), border-color .25s ease, background .25s ease, color .25s ease;
    box-shadow:0 10px 26px rgba(34,197,94,.08);
  }
  .stButton>button:hover {
    transform:translateY(-2px) scale(1.015);
    border-color:rgba(22,163,74,.65);
    background:linear-gradient(135deg, rgba(34,197,94,.26), rgba(2,132,199,.16));
    color:#052e16;
    box-shadow:0 16px 36px rgba(34,197,94,.16);
  }

  .stSelectbox>div>div, .stRadio, .stSlider {
    color:var(--text)!important;
  }

  [data-testid="stSidebar"] .stMarkdown p,
  [data-testid="stSidebar"] .stMarkdown li,
  [data-testid="stSidebar"] .stMarkdown span {
    color:#15803d!important;
  }

  .glass {
    position:relative;
    background:linear-gradient(180deg, rgba(255,255,255,.92), rgba(255,255,255,.72));
    border:1px solid var(--stroke);
    border-radius:var(--radius);
    box-shadow:var(--shadow), inset 0 1px 0 rgba(255,255,255,.85), inset 0 0 0 1px rgba(255,255,255,.25);
    backdrop-filter: blur(18px) saturate(160%);
  }

  .glass-soft {
    background:rgba(255,255,255,.70);
    border:1px solid var(--stroke);
    border-radius:22px;
    box-shadow:0 14px 40px rgba(15,23,42,.08), inset 0 1px 0 rgba(255,255,255,.8);
    backdrop-filter: blur(12px) saturate(150%);
  }

  .hero {
    overflow:hidden;
    padding:30px 34px;
    margin-bottom:22px;
    background:
      repeating-linear-gradient(90deg, rgba(15,23,42,.03) 0 1px, transparent 1px 46px),
      repeating-linear-gradient(0deg, rgba(15,23,42,.03) 0 1px, transparent 1px 46px),
      linear-gradient(120deg, rgba(187,247,208,.55) 0%, rgba(255,255,255,.94) 42%, rgba(191,219,254,.45) 100%);
  }
  .hero:before {
    content:"";
    position:absolute;
    inset:-2px;
    background:
      radial-gradient(circle at 82% 15%, rgba(34,197,94,.24), transparent 30%),
      radial-gradient(circle at 96% 78%, rgba(2,132,199,.18), transparent 28%),
      radial-gradient(circle at 6% 92%, rgba(101,163,13,.16), transparent 32%),
      linear-gradient(120deg, rgba(34,197,94,.09), transparent 46%);
    pointer-events:none;
  }
  .hero:after {
    content:"";
    position:absolute;
    inset:-25% -10%;
    background:
      radial-gradient(circle at 30% 35%, rgba(34,197,94,.12), transparent 34%),
      radial-gradient(circle at 72% 65%, rgba(2,132,199,.10), transparent 34%);
    animation:auroraDrift 16s ease-in-out infinite alternate;
    pointer-events:none;
  }
  @keyframes auroraDrift {
    0%   { transform:translate(0,0) scale(1); }
    100% { transform:translate(3%, -4%) scale(1.08); }
  }
  .hero-grid {
    position:relative;
    z-index:2;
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
    border:1px solid rgba(22,163,74,.28);
    background:rgba(34,197,94,.08);
    border-radius:999px;
    color:#166534;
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
    background:#16a34a;
    box-shadow:0 0 0 0 rgba(22,163,74,.65);
    animation:pulse 1.9s infinite;
  }
  @keyframes pulse {
    0% {box-shadow:0 0 0 0 rgba(22,163,74,.55);}
    70% {box-shadow:0 0 0 12px rgba(22,163,74,0);}
    100% {box-shadow:0 0 0 0 rgba(22,163,74,0);}
  }
  .hero h1 {
    margin:0;
    font-family:var(--font-display);
    font-size:clamp(30px, 4.1vw, 52px);
    line-height:.98;
    letter-spacing:-.03em;
    font-weight:800;
    color:#0f172a;
    white-space:nowrap;
  }
  .hero h1 span {
    background:linear-gradient(90deg, #15803d, #4d7c0f, #0369a1);
    -webkit-background-clip:text;
    background-clip:text;
    color:transparent;
  }
  .hero p {
    margin:16px 0 0;
    max-width:780px;
    color:#334155;
    font-size:15px;
    line-height:1.7;
  }
  .hero-side {
    border:1px solid rgba(15,23,42,.08);
    background:rgba(255,255,255,.55);
    border-radius:22px;
    padding:18px;
  }
  .orb {
    height:132px;
    border-radius:24px;
    background:
      radial-gradient(circle at 52% 44%, #4d7c0f 0 5%, rgba(101,163,13,.9) 5% 6.5%, transparent 7.5%),
      radial-gradient(circle at 52% 44%, transparent 0 20%, rgba(22,163,74,.55) 20% 21.5%, transparent 23%),
      linear-gradient(120deg, rgba(191,219,254,.60) 0%, rgba(220,252,231,.60) 100%);
    border:1px solid rgba(22,163,74,.20);
    position:relative;
    overflow:hidden;
  }
  .orb:after {
    content:"DSC";
    position:absolute;
    inset:auto 18px 16px auto;
    font-family:'JetBrains Mono', monospace;
    color:rgba(15,23,42,.55);
    letter-spacing:.16em;
    font-weight:700;
    z-index:2;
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
    border:1px solid rgba(22,163,74,.18);
    background:linear-gradient(135deg, rgba(220,252,231,.65), rgba(255,255,255,.55));
    color:#1e293b;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:.02em;
  }
  .chip strong {color:#15803d;}

  .section-label {
    margin:0 0 13px;
    color:#15803d;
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
    background:linear-gradient(90deg, rgba(22,163,74,.45), rgba(15,23,42,.08), transparent);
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
    background:linear-gradient(180deg, rgba(255,255,255,.92), rgba(255,255,255,.70));
    border:1px solid var(--stroke);
    border-radius:22px;
    padding:16px 16px;
    min-height:104px;
    box-shadow:0 12px 30px rgba(15,23,42,.06), inset 0 1px 0 rgba(255,255,255,.9);
  }
  .metric-badge:before {
    content:"";
    position:absolute;
    inset:0;
    background:radial-gradient(circle at 90% 10%, rgba(34,197,94,.10), transparent 35%);
    pointer-events:none;
  }
  .metric-badge .val {
    position:relative;
    display:block;
    color:#0f172a;
    font-family:var(--font-display);
    font-size:25px;
    font-weight:700;
    letter-spacing:-.02em;
    font-variant-numeric:tabular-nums;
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
    color:#15803d;
    font-size:12px;
  }

  .panel {
    padding:20px;
    margin-bottom:18px;
  }
  .prediction-card {
    position:relative;
    overflow:hidden;
    padding:24px;
    border-radius:28px;
    border:1px solid rgba(22,163,74,.30);
    background:
      radial-gradient(circle at 18% 20%, rgba(34,197,94,.20), transparent 34%),
      linear-gradient(135deg, #14532d, #0c4a6e);
    box-shadow:0 20px 60px rgba(21,128,61,.18), inset 0 1px 0 rgba(255,255,255,.14);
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
    font-family:var(--font-display);
    font-size:46px;
    font-weight:700;
    letter-spacing:-.02em;
    line-height:1.02;
  }
  .prediction-card .conf {
    margin-top:12px;
    color:#dcfce7;
    font-family:'JetBrains Mono', monospace;
    font-size:13px;
    font-variant-numeric:tabular-nums;
  }

  .top-card {
    position:relative;
    overflow:hidden;
    border-radius:20px;
    padding:16px;
    background:rgba(255,255,255,.75);
    border:1px solid var(--stroke);
    box-shadow:0 10px 26px rgba(15,23,42,.05), inset 0 1px 0 rgba(255,255,255,.85);
    text-align:center;
  }
  .top-card .medal {font-size:28px;}
  .top-card .name {
    display:block;
    margin-top:6px;
    color:#0f172a;
    font-family:var(--font-display);
    font-size:16px;
    font-weight:600;
  }
  .top-card .prob {
    display:block;
    margin-top:4px;
    color:#15803d;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
    font-variant-numeric:tabular-nums;
  }

  .co2-bar-bg {
    height:10px;
    overflow:hidden;
    border-radius:999px;
    background:rgba(15,23,42,.08);
    border:1px solid rgba(15,23,42,.06);
  }
  .co2-bar-fill {
    height:100%;
    border-radius:999px;
    background:linear-gradient(90deg, #16a34a, #65a30d);
    box-shadow:0 0 16px rgba(22,163,74,.25);
  }
  .co2-row {
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:12px;
    margin-bottom:8px;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    font-variant-numeric:tabular-nums;
    color:#334155;
  }

  .warn-box {
    background:rgba(180,83,9,.08);
    border:1px solid rgba(180,83,9,.35);
    color:#78350f;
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
    border:1px dashed rgba(15,23,42,.16);
    border-radius:28px;
    background:linear-gradient(180deg, rgba(255,255,255,.62), rgba(240,253,244,.45));
  }
  .placeholder .icon {
    width:74px;
    height:74px;
    display:grid;
    place-items:center;
    border-radius:24px;
    background:rgba(34,197,94,.10);
    border:1px solid rgba(22,163,74,.22);
    font-size:36px;
    margin-bottom:18px;
  }
  .placeholder h3 {
    margin:0;
    color:#0f172a;
    font-family:var(--font-display);
    font-size:23px;
    font-weight:700;
    letter-spacing:-.01em;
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
    background:rgba(255,255,255,.68);
    border:1px solid rgba(15,23,42,.08);
  }
  .pipeline-step .stage {
    color:#15803d;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    font-weight:700;
  }
  .pipeline-step .op {
    color:#1e293b;
    font-size:13px;
  }
  .pipeline-step .out {
    color:#64748b;
    text-align:right;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
  }

  .sidebar-brand {
    position:relative;
    overflow:hidden;
    display:flex;
    align-items:center;
    gap:12px;
    padding:16px 18px;
    border-radius:24px;
    background:
      radial-gradient(circle at 20% 20%, rgba(34,197,94,.14), transparent 38%),
      linear-gradient(160deg, #ffffff, #eef6f1);
    border:1px solid rgba(22,163,74,.22);
    margin-bottom:16px;
  }
  .brand-mark {
    position:relative;
    z-index:1;
    flex-shrink:0;
    display:grid;
    place-items:center;
    width:42px;
    height:42px;
    border-radius:13px;
    background:linear-gradient(150deg, rgba(255,255,255,.85), rgba(220,252,231,.65));
    border:1px solid rgba(22,163,74,.28);
    box-shadow:0 8px 18px rgba(21,128,61,.14);
  }
  .brand-mark svg { display:block; }
  .sidebar-brand .name {
    position:relative;
    z-index:1;
    color:#0f172a;
    font-family:var(--font-display);
    font-weight:700;
    font-size:21px;
    letter-spacing:-.02em;
    white-space: pre;
  }
  .sidebar-brand .sub {
    position:relative;
    z-index:1;
    margin-top:5px;
    color:#64748b;
    font-family:'JetBrains Mono', monospace;
    font-size:10px;
    letter-spacing:.12em;
    text-transform:uppercase;
  }
  .mini-code {
    position:relative;
    padding:13px;
    padding-left:16px;
    border-radius:16px;
    background:rgba(15,23,42,.04);
    border:1px solid rgba(15,23,42,.08);
    border-left:2px solid rgba(22,163,74,.35);
    color:#334155;
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    line-height:1.9;
  }
  .mini-code:after {
    content:"▋";
    color:#16a34a;
    margin-left:3px;
    animation:blink 1.1s steps(1) infinite;
  }
  .mini-code b {color:#15803d;}
  .gradcam-caption {
    color:#64748b;
    text-align:center;
    font-family:'JetBrains Mono', monospace;
    font-size:10px;
    letter-spacing:.04em;
    margin-top:7px;
  }

  hr {border-color:rgba(15,23,42,.10);}
  .eco-divider {
    display:flex;
    align-items:center;
    gap:14px;
    margin:30px 0 16px;
  }
  .eco-divider span {
    flex:1;
    height:1px;
    background:linear-gradient(90deg, transparent, rgba(22,163,74,.35), rgba(15,23,42,.08));
  }
  .eco-divider span:last-child {
    background:linear-gradient(90deg, rgba(15,23,42,.08), rgba(22,163,74,.35), transparent);
  }
  .stTabs [data-baseweb="tab-list"] {gap:10px;}
  .stTabs [data-baseweb="tab"] {
    border-radius:999px;
    padding:10px 16px;
    background:rgba(255,255,255,.75);
    border:1px solid rgba(15,23,42,.09);
    color:#15803d !important;
    font-family:'JetBrains Mono', monospace;
    font-size:12px;
  }
  .stTabs [data-baseweb="tab"] * {
    color: inherit !important;
  }
  .stTabs [aria-selected="true"] {
    background:linear-gradient(135deg, rgba(34,197,94,.20), rgba(2,132,199,.12)) !important;
    border-color:rgba(22,163,74,.40)!important;
    color:#14532d!important;
  }

  @media (max-width: 900px) {
    .hero-grid, .metric-grid {grid-template-columns:1fr;}
    .main .block-container {padding:1rem;}
    .prediction-card .class {font-size:38px;}
  }

  /* ═══════════════════════════════════════════════════════════════════════
     MOTION LAYER — entrances, hover interactions, ambient life
     ═══════════════════════════════════════════════════════════════════════ */

  ::selection { background:rgba(22,163,74,.22); color:#052e16; }

  ::-webkit-scrollbar { width:10px; height:10px; }
  ::-webkit-scrollbar-track { background:rgba(15,23,42,.05); }
  ::-webkit-scrollbar-thumb {
    background:linear-gradient(180deg, rgba(22,163,74,.55), rgba(2,132,199,.40));
    border-radius:999px;
    border:2px solid rgba(255,255,255,.6);
  }
  ::-webkit-scrollbar-thumb:hover {
    background:linear-gradient(180deg, rgba(22,163,74,.80), rgba(2,132,199,.60));
  }

  @keyframes fadeUp {
    from { opacity:0; transform:translateY(14px); }
    to   { opacity:1; transform:translateY(0); }
  }
  @keyframes heroGlow {
    0%,100% { opacity:1;   transform:translateX(0) rotate(0deg); }
    50%     { opacity:.86; transform:translateX(-1.5%) rotate(.6deg); }
  }
  @keyframes spinSlow { to { transform:rotate(360deg); } }
  @keyframes breathe {
    0%,100% { box-shadow:0 20px 60px rgba(21,128,61,.18); }
    50%     { box-shadow:0 26px 84px rgba(21,128,61,.32); }
  }
  @keyframes uploaderPulse {
    0%,100% { border-color:rgba(22,163,74,.34); box-shadow:0 0 0 rgba(22,163,74,0); }
    50%     { border-color:rgba(22,163,74,.75); box-shadow:0 0 22px rgba(22,163,74,.16); }
  }
  @keyframes floatY {
    0%,100% { transform:translateY(0); }
    50%     { transform:translateY(-6px); }
  }
  @keyframes growX { from { transform:scaleX(0); } to { transform:scaleX(1); } }
  @keyframes sweep { from { background-position:-160% 0; } to { background-position:260% 0; } }
  @keyframes dotBob { 0%,100% { transform:translateY(0) scale(1); } 50% { transform:translateY(-2px) scale(1.15); } }

  @keyframes springIn {
    0%   { opacity:0;   transform:translateY(26px) scale(.92); }
    55%  { opacity:1;   transform:translateY(-6px) scale(1.02); }
    80%  { transform:translateY(2px) scale(.995); }
    100% { transform:translateY(0) scale(1); }
  }
  @keyframes springPop {
    0%   { opacity:0; transform:scale(.85); }
    60%  { opacity:1; transform:scale(1.06); }
    80%  { transform:scale(.98); }
    100% { transform:scale(1); }
  }
  @keyframes tapDown { to { transform:scale(.96); } }

  .glass, .glass-soft, .panel, .metric-badge, .top-card, .pipeline-step,
  .prediction-card, .placeholder, .hero {
    animation:springIn .7s var(--spring) both;
  }
  .metric-grid .metric-badge:nth-child(1){ animation-delay:.03s; }
  .metric-grid .metric-badge:nth-child(2){ animation-delay:.10s; }
  .metric-grid .metric-badge:nth-child(3){ animation-delay:.17s; }
  .metric-grid .metric-badge:nth-child(4){ animation-delay:.24s; }
  .tag-row .chip { animation:springPop .55s var(--spring) both; }
  .tag-row .chip:nth-child(1){ animation-delay:.05s; }
  .tag-row .chip:nth-child(2){ animation-delay:.11s; }
  .tag-row .chip:nth-child(3){ animation-delay:.17s; }
  .tag-row .chip:nth-child(4){ animation-delay:.23s; }
  .tag-row .chip:nth-child(5){ animation-delay:.29s; }

  .glass, .glass-soft, .metric-badge, .top-card, .pipeline-step, .chip {
    transition:transform .5s var(--spring), box-shadow .4s var(--spring-soft), border-color .3s ease, background .3s ease;
  }
  .metric-badge:hover, .top-card:hover, .pipeline-step:hover {
    transform:translateY(-6px) scale(1.015);
    border-color:rgba(22,163,74,.45);
    box-shadow:0 22px 54px rgba(21,128,61,.18), inset 0 1px 0 rgba(255,255,255,.9);
  }
  .metric-badge:active, .top-card:active, .pipeline-step:active {
    transform:translateY(-2px) scale(.98);
    transition:transform .15s ease;
  }
  .chip:hover {
    transform:translateY(-3px) scale(1.07);
    border-color:rgba(22,163,74,.40);
    background:rgba(34,197,94,.12);
  }
  .glass:hover, .glass-soft:hover { border-color:rgba(22,163,74,.24); }

  .hero:before { animation:heroGlow 11s ease-in-out infinite; }
  .pulse-dot { animation:pulse 1.9s infinite, dotBob 1.9s ease-in-out infinite; }

  .orb:before {
    content:"";
    position:absolute;
    inset:0;
    background:conic-gradient(from 140deg, #16a34a, #0284c7, #65a30d, #16a34a);
    -webkit-mask:radial-gradient(circle at 52% 44%, transparent 0 26%, #000 27% 29.5%, transparent 31%);
    mask:radial-gradient(circle at 52% 44%, transparent 0 26%, #000 27% 29.5%, transparent 31%);
    opacity:.75;
    animation:spinSlow 18s linear infinite;
  }
  .orb:after { z-index:2; }

  .prediction-card { animation:fadeUp .6s ease both, breathe 5.5s ease-in-out infinite; }

  .co2-bar-fill { transform-origin:left; animation:growX 1s var(--spring) both; }

  [data-testid="stFileUploader"] { animation:uploaderPulse 3.4s ease-in-out infinite; }

  .placeholder .icon { animation:floatY 3.2s ease-in-out infinite; }

  .section-label:after { background-size:200% 100%; animation:sweep 7s linear infinite; }

  /* ── Sidebar: brand card gets a rotating comet-light sweep around its edge ── */
  .sidebar-brand { animation:fadeUp .5s ease both, breathe 7s ease-in-out infinite; }
  .sidebar-brand:before {
    content:"";
    position:absolute;
    inset:-60%;
    background:conic-gradient(from 0deg,
      transparent 0 265deg,
      rgba(34,197,94,.45) 288deg,
      rgba(2,132,199,.45) 302deg,
      transparent 322deg 360deg);
    animation:spinSlow 7s linear infinite;
    z-index:0;
    pointer-events:none;
  }
  @keyframes blink { 0%,49% { opacity:1; } 50%,100% { opacity:0; } }
  @keyframes markFloat { 0%,100% { transform:translateY(0) rotate(0deg); } 50% { transform:translateY(-3px) rotate(-4deg); } }
  .brand-mark { animation:markFloat 3.6s ease-in-out infinite; }
  @keyframes nodePulse { 0%,100% { transform:scale(1); opacity:1; } 50% { transform:scale(1.35); opacity:.65; } }
  .brand-mark svg circle { animation:nodePulse 2.2s ease-in-out infinite; transform-origin:24px 18px; transform-box:fill-box; }

  /* ── Sidebar: entrance for everything below the brand card ── */
  .mini-code, .sidebar-footer,
  [data-testid="stSidebar"] .stSelectbox,
  [data-testid="stSidebar"] .stRadio,
  [data-testid="stSidebar"] [data-testid="stExpander"] {
    animation:fadeUp .55s ease both;
  }
  .mini-code { transition:border-color .3s ease, box-shadow .3s ease; }
  .mini-code:hover { border-color:rgba(22,163,74,.30); box-shadow:0 10px 26px rgba(21,128,61,.08); }

  /* ── Sidebar: native widget hover / focus motion ── */
  [data-testid="stSidebar"] [data-baseweb="select"] > div {
    transition:border-color .25s ease, box-shadow .25s ease, transform .4s var(--spring);
  }
  [data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
    border-color:rgba(22,163,74,.55)!important;
    transform:translateY(-2px) scale(1.01);
  }
  [data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
    box-shadow:0 0 0 3px rgba(34,197,94,.18)!important;
  }

  [data-testid="stSidebar"] label:has([data-baseweb="radio"]) {
    transition:transform .4s var(--spring);
  }
  [data-testid="stSidebar"] label:has([data-baseweb="radio"]):hover {
    transform:translateX(4px);
  }
  [data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {
    transition:box-shadow .25s ease, transform .3s var(--spring);
  }
  [data-testid="stSidebar"] input:checked + div [data-baseweb="radio"] > div:first-child {
    animation:radioPop .4s var(--spring);
  }
  @keyframes radioPop { 0% { transform:scale(.7); } 60% { transform:scale(1.2); } 100% { transform:scale(1); } }

  [data-testid="stSidebar"] [data-baseweb="checkbox"] {
    transition:transform .35s var(--spring);
  }
  [data-testid="stSidebar"] [data-baseweb="checkbox"]:hover {
    transform:scale(1.10);
  }

  [data-testid="stSidebar"] [role="slider"] {
    transition:box-shadow .3s var(--spring-soft), transform .35s var(--spring);
  }
  [data-testid="stSidebar"] [role="slider"]:hover,
  [data-testid="stSidebar"] [role="slider"]:focus {
    box-shadow:0 0 0 8px rgba(34,197,94,.16)!important;
    transform:scale(1.15);
  }
  [data-testid="stSidebar"] [role="slider"]:active {
    transform:scale(1.25);
    transition:transform .12s ease;
  }

  [data-testid="stSidebar"] [data-testid="stExpander"] summary,
  [data-testid="stSidebar"] details summary {
    transition:background .25s ease, padding-left .3s var(--spring);
    border-radius:10px;
  }
  [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover,
  [data-testid="stSidebar"] details summary:hover {
    background:rgba(34,197,94,.07);
    padding-left:6px;
  }
  [data-testid="stSidebar"] [data-testid="stExpander"] svg {
    transition:transform .4s var(--spring);
  }

  .stButton>button { position:relative; overflow:hidden; }
  .stButton>button:before {
    content:"";
    position:absolute; inset:0;
    background:linear-gradient(120deg, transparent 30%, rgba(255,255,255,.35) 45%, transparent 60%);
    background-size:220% 100%;
    background-position:-140% 0;
    transition:background-position .6s ease;
    pointer-events:none;
  }
  .stButton>button:hover:before { background-position:140% 0; }
  .stButton>button:active {
    transform:scale(.96)!important;
    transition:transform .12s ease!important;
  }

  .stTabs [data-baseweb="tab"] { transition:transform .35s var(--spring), border-color .3s ease, background .3s ease; }
  .stTabs [data-baseweb="tab"]:hover { border-color:rgba(22,163,74,.35); transform:translateY(-2px) scale(1.03); }
  .stTabs [data-baseweb="tab"]:active { transform:scale(.96); transition:transform .12s ease; }
  .stTabs [aria-selected="true"] { transition:transform .35s var(--spring), background .3s ease, border-color .3s ease, color .3s ease; animation:springPop .5s var(--spring) both; }

  /* ═══════════════════════════════════════════════════════════════════════
     LIVE-DEMO LAYER — motion that keeps the screen alive during recording,
     even between clicks, plus a stronger "reveal" the moment a result lands.
     ═══════════════════════════════════════════════════════════════════════ */

  /* Idle sheen — a soft light band periodically sweeps across every card,
     so the dashboard never looks frozen on camera even mid-explanation. */
  @keyframes idleSheen {
    0%, 58%  { transform:translateX(-160%) skewX(-20deg); opacity:0; }
    64%      { opacity:.55; }
    82%      { opacity:0; }
    100%     { transform:translateX(260%) skewX(-20deg); opacity:0; }
  }
  .glass:after, .glass-soft:after, .metric-badge:after, .top-card:after, .prediction-card:after {
    content:"";
    position:absolute;
    top:0; left:0;
    width:38%;
    height:100%;
    background:linear-gradient(100deg, transparent, rgba(255,255,255,.55), transparent);
    animation:idleSheen 9s ease-in-out infinite;
    pointer-events:none;
  }
  .glass { overflow:hidden; }
  .glass-soft { position:relative; overflow:hidden; }
  .glass-soft:after { animation-delay:1.6s; }
  .metric-badge:after { animation-delay:2.8s; }
  .top-card:after { animation-delay:4.1s; }
  .prediction-card:after { animation-delay:.4s; background:linear-gradient(100deg, transparent, rgba(255,255,255,.30), transparent); }

  /* Hero headline carries a slow-moving color shimmer */
  .hero h1 span {
    background-size:300% auto;
    animation:titleShimmer 7s linear infinite;
  }
  @keyframes titleShimmer {
    0%   { background-position:0% center; }
    100% { background-position:300% center; }
  }

  /* Result reveal — a soft radiating pulse the instant a prediction lands,
     a clear visual beat for viewers watching the recording. */
  @keyframes resultBurst {
    0%   { box-shadow:0 20px 60px rgba(21,128,61,.18), 0 0 0 0 rgba(34,197,94,.40); }
    65%  { box-shadow:0 20px 60px rgba(21,128,61,.18), 0 0 0 22px rgba(34,197,94,0); }
    100% { box-shadow:0 20px 60px rgba(21,128,61,.18), 0 0 0 0 rgba(34,197,94,0); }
  }
  .prediction-card { animation:fadeUp .6s ease both, breathe 5.5s ease-in-out infinite, resultBurst 1.1s ease-out both; }

  /* Uploaded image gets a one-shot analysis scan-line the moment it appears */
  div[data-testid="stImage"] {
    position:relative;
    overflow:hidden;
    border-radius:22px;
  }
  div[data-testid="stImage"]:after {
    content:"";
    position:absolute;
    left:0; right:0;
    top:-40%;
    height:32%;
    background:linear-gradient(180deg, transparent, rgba(34,197,94,.40), rgba(2,132,199,.28), transparent);
    animation:scanSweep 1.8s ease-in-out both;
    pointer-events:none;
  }
  @keyframes scanSweep {
    0%   { top:-40%; opacity:0; }
    18%  { opacity:1; }
    82%  { opacity:1; }
    100% { top:108%; opacity:0; }
  }

  /* Floating leaf particles drift up through the hero, reinforcing the
     green-computing motif with continuous ambient motion. */
  .eco-particle {
    position:absolute;
    bottom:-8%;
    font-size:18px;
    opacity:0;
    z-index:1;
    pointer-events:none;
    animation:leafFloat 9s ease-in infinite;
    filter:saturate(1.15);
  }
  @keyframes leafFloat {
    0%   { transform:translateY(0) rotate(0deg); opacity:0; }
    10%  { opacity:.55; }
    82%  { opacity:.22; }
    100% { transform:translateY(-190px) rotate(55deg); opacity:0; }
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration:.001ms !important;
      animation-iteration-count:1 !important;
      transition-duration:.001ms !important;
    }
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
                             facecolor='#ffffff',
                             gridspec_kw={'wspace': 0.08})

    for ax in axes:
        ax.set_facecolor('#ffffff')
        ax.axis('off')

    # Panel 1 — Original
    axes[0].imshow(img_rgb, cmap='gray' if ds_key != 'cifar10' else None,
                   interpolation='nearest')
    axes[0].set_title('Original', color='#475569',
                      fontsize=9, fontfamily='monospace', pad=6)

    # Panel 2 — Heatmap
    hm = axes[1].imshow(cam, cmap='jet', interpolation='bilinear')
    axes[1].set_title('Grad-CAM', color='#475569',
                      fontsize=9, fontfamily='monospace', pad=6)

    # Panel 3 — Overlay with label
    axes[2].imshow(overlay, interpolation='bilinear')
    axes[2].set_title(
        f'{class_names[pred_class]}  {pred_conf*100:.1f}%',
        color='#15803d', fontsize=9, fontweight='bold',
        fontfamily='monospace', pad=6)

    # Colorbar on heatmap
    cbar = fig.colorbar(hm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors='#475569', labelsize=7)
    cbar.outline.set_edgecolor('#cbd5e1')

    fig.patch.set_facecolor('#ffffff')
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
        "co2_greennet":0.000208,"co2_mobilenet":0.001129,
        "emoji":"🔢","desc":"Handwritten digit recognition · 28×28 grayscale",
    },
    "Fashion-MNIST": {
        "in_channels":1,"base_channels":16,"img_size":28,
        "weights_file":"greennet_fashion.pth",
        "mean":(0.2860,),"std":(0.3530,),
        "normalize":False,"raw_scale":255.0,
        "classes":["T-shirt","Trouser","Pullover","Dress","Coat",
                   "Sandal","Shirt","Sneaker","Bag","Ankle boot"],
        "co2_greennet":0.000702,"co2_mobilenet":0.003383,
        "emoji":"👗","desc":"Clothing article recognition · 28×28 grayscale",
    },
    "CIFAR-10": {
        "in_channels":3,"base_channels":64,"img_size":32,
        "weights_file":"greennet_cifar.pth",
        "mean":(0.4914,0.4822,0.4465),"std":(0.2023,0.1994,0.2010),
        "normalize":True,
        "classes":["Airplane","Automobile","Bird","Cat","Deer",
                   "Dog","Frog","Horse","Ship","Truck"],
        "co2_greennet":0.002583,"co2_mobilenet":0.004562 ,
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

    colors = ["#16a34a" if i == pred_class else "rgba(15,23,42,.07)" for i in order]
    bcolors = ["#15803d" if i == pred_class else "rgba(15,23,42,.18)" for i in order]

    fig = go.Figure(go.Bar(
        x=sorted_probs,
        y=sorted_names,
        orientation="h",
        marker=dict(color=colors, line=dict(color=bcolors, width=1.2)),
        text=[f"{p*100:.1f}%" for p in sorted_probs],
        textposition="outside",
        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#334155"),
        hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter", color="#0f172a", size=12),
        xaxis=dict(
            range=[0, min(1.0, max(float(max(probs))*1.25, .10))],
            showgrid=True,
            gridcolor="rgba(15,23,42,.08)",
            tickformat=".0%",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#64748b"),
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family="Inter", size=12, color="#334155"),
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
        number=dict(suffix="%", font=dict(size=34, family="Inter", color="#0f172a")),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=0, tickcolor="rgba(0,0,0,0)"),
            bar=dict(color="#16a34a", thickness=.28),
            bgcolor="rgba(15,23,42,.06)",
            borderwidth=0,
            steps=[
                dict(range=[0, 50], color="rgba(225,29,72,.14)"),
                dict(range=[50, 80], color="rgba(180,83,9,.14)"),
                dict(range=[80, 100], color="rgba(22,163,74,.16)"),
            ],
            threshold=dict(line=dict(color="#4d7c0f", width=3), thickness=.75, value=value),
        ),
    ))
    fig.update_layout(
        paper_bgcolor="#ffffff",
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
            color=["#16a34a", "rgba(15,23,42,.10)"],
            line=dict(color=["#15803d", "rgba(15,23,42,.20)"], width=1.2),
        ),
        text=[f"{gn:.3f} g", f"{mob:.3f} g"],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>%{y:.4f} g CO2<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter", color="#0f172a", size=12),
        yaxis=dict(
            title="g CO2",
            gridcolor="rgba(15,23,42,.08)",
            zeroline=False,
            tickfont=dict(color="#64748b", family="JetBrains Mono, monospace", size=10),
        ),
        xaxis=dict(tickfont=dict(color="#334155", family="Inter", size=12)),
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
        <span>GreenNet</span><span style="color:#15803d;">{gn*1000:.3f} g CO2</span>
      </div>
      <div class="co2-bar-bg"><div class="co2-bar-fill" style="width:{gn_pct:.1f}%;"></div></div>

      <div class="co2-row" style="margin-top:14px;">
        <span>MobileNetV2</span><span>{mob*1000:.3f} g CO2</span>
      </div>
      <div class="co2-bar-bg"><div style="height:100%; width:100%; border-radius:999px; background:rgba(100,116,139,.55);"></div></div>

      <div style="margin-top:16px; display:grid; grid-template-columns:1fr 1fr; gap:10px;">
        <div class="top-card">
          <span class="prob">CO2 REDUCTION</span>
          <span class="name" style="color:#15803d;">{pct:.1f}%</span>
        </div>
        <div class="top-card">
          <span class="prob">SAVED / RUN</span>
          <span class="name">{saved*1000:.3f} g</span>
        </div>
      </div>
      <div style="margin-top:12px; color:#475569; font-size:12px; line-height:1.55;">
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
        badge = "color:#15803d;" if "Grad-CAM" in op else ""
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
      <div class="brand-mark">
        <svg width="24" height="24" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="leafGrad" x1="4" y1="30" x2="29" y2="5" gradientUnits="userSpaceOnUse">
              <stop offset="0" stop-color="#65a30d"/>
              <stop offset="1" stop-color="#16a34a"/>
            </linearGradient>
          </defs>
          <path d="M6 28C4 16 12 5 27 5C27 20 18 28 6 28Z" fill="url(#leafGrad)"/>
          <path d="M7 27C11 19 15 13 24 8" stroke="#f0fdf4" stroke-width="1.3" stroke-linecap="round" opacity=".75"/>
          <path d="M19 13H24V18" stroke="#0284c7" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
          <circle cx="24" cy="18" r="2" fill="#0284c7"/>
        </svg>
      </div>
      <div class="name">GreenNet    🍀</div>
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
    <div class="sidebar-footer" style="font-family:'JetBrains Mono',monospace;font-size:10px;color:#475569;line-height:1.7;">
      Dept. of CSE · East West University<br>
      <span class="pulse-dot" style="display:inline-block;vertical-align:middle;margin-right:6px;"></span>Dhaka, Bangladesh<br><br>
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
  <span class="eco-particle" style="left:6%; animation-delay:0s;">🍃</span>
  <span class="eco-particle" style="left:34%; animation-delay:2.4s;">🌿</span>
  <span class="eco-particle" style="left:61%; animation-delay:4.8s;">🍃</span>
  <span class="eco-particle" style="left:88%; animation-delay:1.2s;">🌿</span>
  <div class="hero-grid">
    <div>
      <div class="eyebrow"><span class="pulse-dot"></span> Interactive Inference + Explainable AI</div>
      <h1>🌿 GreenNet <span>Research Dashboard ♻️</span></h1>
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
            <div style="color:#475569;font-size:13px;line-height:1.6;margin-bottom:12px;">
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
                        fig_gc.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#ffffff")
                        buf.seek(0)
                        plt.close(fig_gc)

                        st.image(buf)
                        st.markdown(f"""
                        <div class="gradcam-caption">
                          Target layer: <code>stage4.dsblock.pw</code> · opacity {gradcam_alpha:.2f}
                          · predicted <b style="color:#15803d;">{cfg['classes'][gc_pred]}</b> ({gc_conf*100:.1f}%)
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
        **GreenNet: A Memory-Efficient Depthwise Separable Residual Architecture and Multicriteria Green Score for Sustainable Edge AI**  
        Dept. of CSE, East West University, Dhaka, Bangladesh.

        This Streamlit app is structured for live demonstration: select a dataset, load the corresponding
        trained weights, upload an image, and inspect the prediction with Grad-CAM.
        """)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="eco-divider"><span></span><svg width="14" height="14" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M6 28C4 16 12 5 27 5C27 20 18 28 6 28Z" fill="#22c55e" opacity=".55"/>
</svg><span></span></div>
<div style="display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap;
            font-family:'JetBrains Mono',monospace;font-size:10px;color:#475569;padding-bottom:8px;">
  <div>GreenNet Research Dashboard · Interactive inference · Grad-CAM · Green AI</div>
  <div>GreenScore = Accuracy / (CO2 x Size x Latency)^(1/3)</div>
</div>
""", unsafe_allow_html=True)
