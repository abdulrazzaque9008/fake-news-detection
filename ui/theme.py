"""
theme.py - colours and global CSS for the whole app.

All colours are defined once here so every page, card and chart matches.
"""

import streamlit as st

# ---------------------------------------------------------------------------
# Colour tokens
# ---------------------------------------------------------------------------
BACKGROUND = "#0B0F19"
SURFACE = "#111827"
SURFACE_2 = "#151B2B"
BORDER = "rgba(148, 163, 184, 0.14)"
TEXT = "#F1F5F9"
TEXT_2 = "#94A3B8"
MUTED = "#64748B"

PRIMARY = "#6366F1"     # indigo
PRIMARY_2 = "#818CF8"
CYAN = "#22D3EE"
VIOLET = "#A78BFA"
SUCCESS = "#4ADE80"
WARNING = "#FBBF24"
DANGER = "#F87171"

# Chart colours (validated for colour-blind separation on the dark card surface)
FAKE_COLOR = "#e66767"   # red  = Fake
REAL_COLOR = "#3987e5"   # blue = Real
MODEL_COLORS = {
    "Logistic Regression": "#3987e5",
    "Naive Bayes": "#d95926",
    "SVM": "#199e70",
}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #0B0F19; --surface: #111827; --surface-2: #151B2B;
  --border: rgba(148, 163, 184, 0.14); --border-strong: rgba(148, 163, 184, 0.24);
  --text: #F1F5F9; --text-2: #94A3B8; --muted: #64748B;
  --primary: #6366F1; --primary-2: #818CF8; --cyan: #22D3EE; --violet: #A78BFA;
  --success: #4ADE80; --warning: #FBBF24; --danger: #F87171;
  --fake: #e66767; --real: #3987e5;
  --radius: 16px;
}

/* ---------- Base ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"], button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp {
  background:
    radial-gradient(900px 480px at 8% -8%, rgba(99, 102, 241, 0.13), transparent 60%),
    radial-gradient(700px 420px at 95% 0%, rgba(34, 211, 238, 0.06), transparent 60%),
    var(--bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem;
}
h1, h2, h3, h4 { letter-spacing: -0.02em; }
code, pre { font-family: 'JetBrains Mono', ui-monospace, monospace; }
a { color: var(--primary-2); }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0E1424 0%, #0B0F19 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a,
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
  border-radius: 10px; padding: 0.45rem 0.7rem; margin: 1px 0;
  border: 1px solid transparent; transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
  background: rgba(99, 102, 241, 0.08); border-color: var(--border);
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.3rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.fx-nav-label) { margin-bottom: 0; }
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] p { font-size: 0.92rem; font-weight: 500; }

.fx-brand { display: flex; align-items: center; gap: 12px; padding: 4px 4px 18px 4px;
  border-bottom: 1px solid var(--border); margin-bottom: 14px; }
.fx-brand-logo { width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--primary), var(--violet)); color: white;
  box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35); flex-shrink: 0; }
.fx-brand-text { line-height: 1.1; }
.fx-brand-title { font-weight: 800; font-size: 0.95rem; color: var(--text); letter-spacing: 0.04em; }
.fx-brand-sub { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.18em; color: var(--cyan); margin-top: 4px; }
.fx-nav-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.14em; color: var(--muted);
  text-transform: uppercase; margin: 0; padding: 12px 0 2px 6px; }
.fx-side-footer { margin-top: 26px; padding: 14px; border: 1px solid var(--border); border-radius: 12px;
  background: rgba(17, 24, 39, 0.6); font-size: 0.76rem; color: var(--text-2); line-height: 1.55; }
.fx-side-footer b { color: var(--text); }
.fx-status-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  background: var(--success); margin-right: 6px; box-shadow: 0 0 0 3px rgba(74, 222, 128, 0.15); }
.fx-status-dot.off { background: var(--warning); box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.15); }

/* ---------- Animations ---------- */
@keyframes fxFadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes fxGrow { from { stroke-dashoffset: var(--ring-full); } }
.fx-anim { animation: fxFadeUp 0.45s ease-out both; }
.fx-d1 { animation-delay: 0.05s; } .fx-d2 { animation-delay: 0.1s; }
.fx-d3 { animation-delay: 0.15s; } .fx-d4 { animation-delay: 0.2s; }
@media (prefers-reduced-motion: reduce) {
  .fx-anim, .fx-ring-value { animation: none !important; }
  .fx-card, .fx-stage { transition: none !important; }
}

/* ---------- Cards ---------- */
.fx-card {
  background: linear-gradient(180deg, rgba(21, 27, 43, 0.88), rgba(17, 24, 39, 0.88));
  border: 1px solid var(--border); border-radius: var(--radius); padding: 20px 22px;
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.fx-card.hover:hover { transform: translateY(-3px); border-color: rgba(129, 140, 248, 0.38);
  box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45); }
.fx-grid { display: grid; gap: 16px; }
.fx-grid.kpi { grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }
.fx-grid.three { grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.fx-grid.two { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }

/* Icon chip */
.fx-icon { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; flex-shrink: 0; }
.fx-icon svg { width: 20px; height: 20px; }
.fx-tone-primary { background: rgba(99, 102, 241, 0.14); color: var(--primary-2); }
.fx-tone-cyan { background: rgba(34, 211, 238, 0.12); color: var(--cyan); }
.fx-tone-violet { background: rgba(167, 139, 250, 0.13); color: var(--violet); }
.fx-tone-success { background: rgba(74, 222, 128, 0.12); color: var(--success); }
.fx-tone-warning { background: rgba(251, 191, 36, 0.12); color: var(--warning); }
.fx-tone-danger { background: rgba(248, 113, 113, 0.13); color: var(--danger); }
.fx-tone-real { background: rgba(57, 135, 229, 0.15); color: #6da7ec; }

/* KPI card */
.fx-kpi { display: flex; flex-direction: column; gap: 14px; }
.fx-kpi-top { display: flex; align-items: center; justify-content: space-between; }
.fx-kpi-value { font-size: 2.05rem; font-weight: 800; color: var(--text); letter-spacing: -0.03em; line-height: 1; }
.fx-kpi-label { font-size: 0.85rem; color: var(--text-2); font-weight: 500; }
.fx-kpi-hint { font-size: 0.72rem; color: var(--muted); }

/* ---------- Headers ---------- */
.fx-eyebrow { display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 999px;
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.14em; color: var(--primary-2);
  background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(129, 140, 248, 0.25); text-transform: uppercase; }
.fx-eyebrow .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); }
.fx-page-title { font-size: 2.1rem; font-weight: 800; color: var(--text); margin: 14px 0 6px 0; line-height: 1.15; }
.fx-page-sub { font-size: 1.02rem; color: var(--text-2); max-width: 760px; line-height: 1.6; margin: 0; }
.fx-section { display: flex; align-items: center; gap: 12px; margin: 34px 0 14px 0; }
.fx-section h3 { font-size: 1.2rem; font-weight: 700; color: var(--text); margin: 0; padding: 0; }
.fx-section p { font-size: 0.86rem; color: var(--text-2); margin: 2px 0 0 0; }

/* Hero */
.fx-hero { position: relative; overflow: hidden; padding: 38px 38px 34px 38px; border-radius: 22px;
  border: 1px solid var(--border);
  background:
    radial-gradient(600px 300px at 85% 10%, rgba(34, 211, 238, 0.10), transparent 60%),
    radial-gradient(700px 360px at 0% 100%, rgba(99, 102, 241, 0.18), transparent 60%),
    linear-gradient(180deg, rgba(21, 27, 43, 0.9), rgba(13, 18, 32, 0.9)); }
.fx-hero::after { content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(148,163,184,0.05) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(148,163,184,0.05) 1px, transparent 1px);
  background-size: 34px 34px; mask-image: linear-gradient(180deg, black, transparent 85%);
  -webkit-mask-image: linear-gradient(180deg, black, transparent 85%); }
.fx-hero h1 { font-size: clamp(2rem, 4.2vw, 3.1rem); font-weight: 800; line-height: 1.08;
  margin: 18px 0 14px 0; color: var(--text); padding: 0; }
.fx-hero h1 .grad { background: linear-gradient(90deg, #A5B4FC, #67E8F9);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.fx-hero p { font-size: 1.08rem; color: var(--text-2); max-width: 680px; line-height: 1.6; margin: 0; }
.fx-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 20px; position: relative; z-index: 1; }
.fx-chip { font-size: 0.76rem; font-weight: 600; color: var(--text-2); padding: 6px 12px; border-radius: 999px;
  border: 1px solid var(--border); background: rgba(15, 23, 42, 0.6); display: inline-flex; align-items: center; gap: 6px; }
.fx-chip svg { width: 14px; height: 14px; color: var(--cyan); }

/* ---------- Pipeline ---------- */
.fx-pipeline { display: grid; grid-template-columns: repeat(6, 1fr); gap: 14px; }
.fx-stage { position: relative; padding: 16px 14px; border-radius: 14px; border: 1px solid var(--border);
  background: rgba(17, 24, 39, 0.75); transition: transform 0.2s ease, border-color 0.2s ease; }
.fx-stage:hover { transform: translateY(-3px); border-color: rgba(34, 211, 238, 0.35); }
.fx-stage-num { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.12em; color: var(--muted); margin: 12px 0 2px 0; }
.fx-stage-title { font-size: 0.86rem; font-weight: 700; color: var(--text); letter-spacing: 0.02em; }
.fx-stage-desc { font-size: 0.76rem; color: var(--text-2); line-height: 1.45; margin-top: 6px; }
.fx-stage:not(:last-child)::after { content: ""; position: absolute; top: 34px; right: -14px; width: 14px; height: 2px;
  background: linear-gradient(90deg, rgba(99,102,241,0.7), rgba(34,211,238,0.7)); }
@media (max-width: 1100px) {
  .fx-pipeline { grid-template-columns: repeat(3, 1fr); }
  .fx-stage:nth-child(3)::after { display: none; }
}
@media (max-width: 640px) {
  .fx-pipeline { grid-template-columns: 1fr; }
  .fx-stage:not(:last-child)::after { top: auto; bottom: -14px; right: auto; left: 32px; width: 2px; height: 14px; display: block; }
}

/* Architecture flow (About page) */
.fx-flow { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.fx-flow-node { padding: 10px 14px; border-radius: 12px; border: 1px solid var(--border);
  background: rgba(17, 24, 39, 0.8); font-size: 0.82rem; font-weight: 600; color: var(--text);
  display: inline-flex; align-items: center; gap: 8px; }
.fx-flow-node small { display: block; font-weight: 500; color: var(--muted); font-size: 0.7rem; }
.fx-flow-arrow { color: var(--primary-2); font-size: 1rem; }

/* ---------- Model cards ---------- */
.fx-model { position: relative; }
.fx-model.best { border-color: rgba(74, 222, 128, 0.45);
  box-shadow: 0 0 0 1px rgba(74, 222, 128, 0.15), 0 14px 36px rgba(2, 6, 23, 0.4); }
.fx-model-head { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }
.fx-model-name { font-weight: 700; font-size: 1.02rem; color: var(--text); }
.fx-model-type { font-size: 0.74rem; color: var(--muted); }
.fx-swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.fx-badge { position: absolute; top: 16px; right: 16px; font-size: 0.64rem; font-weight: 800; letter-spacing: 0.12em;
  padding: 4px 9px; border-radius: 999px; color: #052e16; background: var(--success); }
.fx-metric-row { display: flex; justify-content: space-between; align-items: baseline; padding: 8px 0;
  border-top: 1px dashed rgba(148, 163, 184, 0.12); font-size: 0.88rem; color: var(--text-2); }
.fx-metric-row b { color: var(--text); font-weight: 700; font-size: 0.98rem; font-variant-numeric: tabular-nums; }
.fx-top { font-size: 0.6rem; font-weight: 800; letter-spacing: 0.1em; color: var(--success);
  border: 1px solid rgba(74, 222, 128, 0.4); padding: 1px 6px; border-radius: 6px; margin-right: 8px; vertical-align: 2px; }

/* Best-model banner */
.fx-banner { display: flex; align-items: center; gap: 20px; flex-wrap: wrap; padding: 22px 26px; border-radius: 18px;
  border: 1px solid rgba(74, 222, 128, 0.3);
  background: radial-gradient(500px 200px at 0% 0%, rgba(74, 222, 128, 0.12), transparent 70%),
              linear-gradient(180deg, rgba(21, 27, 43, 0.92), rgba(17, 24, 39, 0.92)); }
.fx-banner-label { font-size: 0.7rem; font-weight: 800; letter-spacing: 0.16em; color: var(--success); }
.fx-banner-title { font-size: 1.6rem; font-weight: 800; color: var(--text); margin-top: 2px; }
.fx-banner-stats { display: flex; gap: 26px; margin-left: auto; flex-wrap: wrap; }
.fx-banner-stat b { display: block; font-size: 1.4rem; font-weight: 800; color: var(--text); font-variant-numeric: tabular-nums; }
.fx-banner-stat span { font-size: 0.74rem; color: var(--text-2); }

/* ---------- Callouts ---------- */
.fx-callout { display: flex; gap: 14px; align-items: flex-start; padding: 16px 18px; border-radius: 14px;
  border: 1px solid var(--border); background: rgba(17, 24, 39, 0.7); font-size: 0.9rem; color: var(--text-2); line-height: 1.6; }
.fx-callout b, .fx-callout strong { color: var(--text); }
.fx-callout.warning { border-color: rgba(251, 191, 36, 0.3); background: rgba(251, 191, 36, 0.06); }
.fx-callout.info { border-color: rgba(99, 102, 241, 0.3); background: rgba(99, 102, 241, 0.06); }
.fx-callout.success { border-color: rgba(74, 222, 128, 0.3); background: rgba(74, 222, 128, 0.06); }
.fx-callout.danger { border-color: rgba(248, 113, 113, 0.3); background: rgba(248, 113, 113, 0.06); }
.fx-callout-title { font-weight: 700; color: var(--text); margin-bottom: 2px; }

/* ---------- Result card ---------- */
.fx-result { padding: 24px; border-radius: 18px; border: 1px solid var(--border); }
.fx-result.fake { border-color: rgba(230, 103, 103, 0.45);
  background: radial-gradient(420px 220px at 100% 0%, rgba(230, 103, 103, 0.14), transparent 70%),
              linear-gradient(180deg, rgba(21, 27, 43, 0.95), rgba(17, 24, 39, 0.95)); }
.fx-result.real { border-color: rgba(57, 135, 229, 0.5);
  background: radial-gradient(420px 220px at 100% 0%, rgba(57, 135, 229, 0.16), transparent 70%),
              linear-gradient(180deg, rgba(21, 27, 43, 0.95), rgba(17, 24, 39, 0.95)); }
.fx-result-label { font-size: 0.7rem; font-weight: 800; letter-spacing: 0.16em; color: var(--muted); }
.fx-result-main { display: flex; align-items: center; gap: 22px; margin: 14px 0 18px 0; flex-wrap: wrap; }
.fx-verdict { font-size: 1.65rem; font-weight: 800; letter-spacing: 0.01em; display: flex; align-items: center; gap: 10px; }
.fx-verdict svg { width: 28px; height: 28px; }
.fx-verdict.fake { color: var(--fake); } .fx-verdict.real { color: #6da7ec; }
.fx-verdict-sub { font-size: 0.86rem; color: var(--text-2); margin-top: 4px; }
.fx-facts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.fx-fact { padding: 10px 12px; border-radius: 11px; background: rgba(11, 15, 25, 0.55); border: 1px solid var(--border); }
.fx-fact span { display: block; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; color: var(--muted); text-transform: uppercase; }
.fx-fact b { font-size: 0.92rem; color: var(--text); font-weight: 600; }
.fx-ring-value { animation: fxGrow 0.9s ease-out both; }

/* Empty state */
.fx-empty { text-align: center; padding: 42px 24px; border: 1px dashed var(--border-strong); border-radius: 18px;
  background: rgba(17, 24, 39, 0.45); color: var(--text-2); }
.fx-empty .fx-icon { margin: 0 auto 12px auto; width: 48px; height: 48px; }
.fx-empty-title { font-weight: 700; color: var(--text); font-size: 1.02rem; margin-bottom: 4px; }
.fx-empty p { font-size: 0.88rem; margin: 0 auto; max-width: 420px; line-height: 1.55; }

/* Highlighted article text */
.fx-text { font-size: 0.92rem; line-height: 1.95; color: var(--text-2); padding: 18px 20px; border-radius: 14px;
  background: rgba(11, 15, 25, 0.6); border: 1px solid var(--border); max-height: 340px; overflow-y: auto; }
.fx-hl { padding: 1px 5px; border-radius: 5px; font-weight: 600; }
.fx-hl.fake { background: rgba(230, 103, 103, 0.18); color: #fca5a5; border-bottom: 2px solid var(--fake); }
.fx-hl.real { background: rgba(57, 135, 229, 0.2); color: #93c5fd; border-bottom: 2px solid var(--real); }
.fx-legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: 0.78rem; color: var(--text-2); margin: 8px 0; }

/* Tables */
.fx-table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 14px; background: rgba(17, 24, 39, 0.7); }
table.fx-table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
.fx-table th { text-align: left; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--muted); padding: 12px 14px; border-bottom: 1px solid var(--border); background: rgba(11, 15, 25, 0.45); white-space: nowrap; }
.fx-table td { padding: 11px 14px; color: var(--text-2); border-bottom: 1px solid rgba(148, 163, 184, 0.07);
  font-variant-numeric: tabular-nums; white-space: nowrap; }
.fx-table td:first-child { color: var(--text); font-weight: 600; }
.fx-table tr:last-child td { border-bottom: none; }
.fx-table tr.hl td { background: rgba(74, 222, 128, 0.06); }
.fx-table tr:hover td { background: rgba(99, 102, 241, 0.06); }
.fx-table td.num, .fx-table th.num { text-align: right; }

/* Documentation (About page) */
.fx-doc h4 { font-size: 1rem; font-weight: 700; color: var(--text); margin: 0 0 8px 0; display: flex; align-items: center; gap: 10px; }
.fx-doc p, .fx-doc li { font-size: 0.88rem; color: var(--text-2); line-height: 1.65; }
.fx-doc ul { padding-left: 1.1rem; margin: 0; }

/* Footer */
.fx-footer { margin-top: 48px; padding-top: 18px; border-top: 1px solid var(--border); display: flex;
  justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 0.78rem; color: var(--muted); }

/* ---------- Streamlit widgets ---------- */
.stButton > button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"] {
  border-radius: 11px; font-weight: 600; padding: 0.55rem 1.1rem; transition: all 0.18s ease; }
[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #6366F1, #7C3AED); border: 1px solid rgba(167, 139, 250, 0.4);
  box-shadow: 0 6px 18px rgba(99, 102, 241, 0.28); }
[data-testid="stBaseButton-primary"]:hover { transform: translateY(-1px); box-shadow: 0 10px 24px rgba(99, 102, 241, 0.4);
  border-color: rgba(196, 181, 253, 0.6); }
[data-testid="stBaseButton-secondary"] { background: rgba(17, 24, 39, 0.8); border: 1px solid var(--border-strong); }
[data-testid="stBaseButton-secondary"]:hover { border-color: rgba(129, 140, 248, 0.6); color: var(--text); transform: translateY(-1px); }
.stTextArea textarea, .stTextInput input {
  background: rgba(11, 15, 25, 0.75) !important; border-radius: 12px !important; font-size: 0.95rem; }
.stTextArea textarea { line-height: 1.6; }
[data-baseweb="textarea"], [data-baseweb="input"] { border-radius: 12px !important; border-color: var(--border-strong) !important; }
[data-baseweb="select"] > div { border-radius: 12px; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
[data-testid="stTabs"] [data-baseweb="tab"] { padding: 8px 14px; border-radius: 10px 10px 0 0; font-weight: 600; }
[data-testid="stExpander"] details { border-radius: 14px; border-color: var(--border); background: rgba(17, 24, 39, 0.55); }
[data-testid="stPlotlyChart"] { border: 1px solid var(--border); border-radius: var(--radius);
  background: rgba(17, 24, 39, 0.7); padding: 8px 6px 2px 6px; }
.fx-hint { font-size: 0.78rem; color: var(--muted); }

/* Tablet: let Streamlit columns wrap instead of becoming too narrow */
@media (max-width: 1180px) {
  [data-testid="stMain"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stMain"] [data-testid="stColumn"] { flex: 1 1 340px !important; min-width: 340px !important; }
}
@media (max-width: 640px) {
  [data-testid="stMain"] [data-testid="stColumn"] { min-width: 100% !important; }
  .fx-hero { padding: 26px 22px; }
  .fx-facts { grid-template-columns: 1fr; }
}
</style>
"""


def inject_css():
    """Add the global stylesheet to the page (call once per run)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def highlight_active_page(url_path):
    """Give the sidebar link of the current page an accent bar.

    Streamlit marks the active link only with a generated class name, so we target it by its href
    (the default page has an empty href).
    """
    selector = f'[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{url_path}"]'
    st.markdown(
        f"<style>{selector} {{ background: linear-gradient(90deg, rgba(99, 102, 241, 0.24), "
        f"rgba(99, 102, 241, 0.05)) !important; border-color: rgba(129, 140, 248, 0.35); "
        f"box-shadow: inset 3px 0 0 #818CF8; }} {selector} p {{ color: #FFFFFF; font-weight: 600; }}</style>",
        unsafe_allow_html=True,
    )
