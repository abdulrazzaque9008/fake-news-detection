"""
components.py - reusable UI building blocks (cards, headers, result panel, ...).

Every function either returns an HTML string or renders it with render_html().
Values shown here always come from the backend results; nothing is invented.
"""

import html
import re

import streamlit as st

from ui.data import display_name, feature_description
from ui.icons import icon
from ui.theme import MODEL_COLORS


def button_row():
    """A row for buttons that keeps each button at its natural width and wraps on small screens.

    Uses st.container(horizontal=True) when available (Streamlit 1.46+), otherwise columns.
    """
    try:
        return st.container(horizontal=True, gap="small")
    except TypeError:
        return st.container()


def render_html(markup):
    """Render trusted HTML built by this module.

    st.markdown is used (not st.html) because st.html strips inline SVG icons.
    Newlines are flattened so Markdown never turns indented HTML into a code block.
    """
    st.markdown(" ".join(markup.split("\n")), unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value))


def pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


# ---------------------------------------------------------------------------
# Headers
# ---------------------------------------------------------------------------
def render_page_header(eyebrow, title, subtitle):
    render_html(
        f'<div class="fx-anim"><span class="fx-eyebrow"><span class="dot"></span>{esc(eyebrow)}</span>'
        f'<div class="fx-page-title">{esc(title)}</div>'
        f'<p class="fx-page-sub">{subtitle}</p></div>'
    )


def render_section_header(title, subtitle="", icon_name="layers", tone="primary"):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    render_html(
        f'<div class="fx-section"><div class="fx-icon fx-tone-{tone}">{icon(icon_name)}</div>'
        f"<div><h3>{esc(title)}</h3>{sub}</div></div>"
    )


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def metric_card_html(value, label, icon_name, tone="primary", hint="", delay=0):
    hint_html = f'<div class="fx-kpi-hint">{esc(hint)}</div>' if hint else ""
    return (
        f'<div class="fx-card hover fx-kpi fx-anim fx-d{delay}">'
        f'<div class="fx-kpi-top"><div class="fx-icon fx-tone-{tone}">{icon(icon_name)}</div>{hint_html}</div>'
        f'<div><div class="fx-kpi-value">{esc(value)}</div>'
        f'<div class="fx-kpi-label">{esc(label)}</div></div></div>'
    )


def render_metric_cards(cards):
    """cards: list of dicts with value, label, icon, tone, hint."""
    items = "".join(
        metric_card_html(c["value"], c["label"], c["icon"], c.get("tone", "primary"),
                         c.get("hint", ""), delay=min(i + 1, 4))
        for i, c in enumerate(cards)
    )
    render_html(f'<div class="fx-grid kpi">{items}</div>')


def render_callout(body, title="", kind="info", icon_name="info"):
    tone = {"info": "primary", "warning": "warning", "success": "success", "danger": "danger"}[kind]
    title_html = f'<div class="fx-callout-title">{esc(title)}</div>' if title else ""
    render_html(
        f'<div class="fx-callout {kind}"><div class="fx-icon fx-tone-{tone}">{icon(icon_name)}</div>'
        f"<div>{title_html}{body}</div></div>"
    )


def render_empty_state(title, body, icon_name="search"):
    render_html(
        f'<div class="fx-empty fx-anim"><div class="fx-icon fx-tone-primary">{icon(icon_name, 24)}</div>'
        f'<div class="fx-empty-title">{esc(title)}</div><p>{body}</p></div>'
    )


def render_disclaimer():
    render_callout(
        "This model classifies articles based on linguistic patterns learned from the training "
        "dataset. It does not independently verify factual claims.",
        title="Not a fact-checker", kind="warning", icon_name="shield",
    )


# ---------------------------------------------------------------------------
# Pipeline / architecture
# ---------------------------------------------------------------------------
PIPELINE_STAGES = [
    ("database", "News Data", "ISOT dataset: fake & real articles, labelled 0 / 1", "primary"),
    ("filter", "Text Cleaning", "Lowercase, strip URLs/HTML/symbols, remove source tags & duplicates", "cyan"),
    ("grid", "TF-IDF Vectorization", f"{feature_description()}, fitted on training text only", "violet"),
    ("cpu", "Model Training", "LR, Naive Bayes and Linear SVM, tuned with 5-fold cross-validation", "primary"),
    ("target", "Prediction", "One saved pipeline: same cleaning + TF-IDF applied to any new article", "cyan"),
    ("lightbulb", "Explainability", "Word weights show which terms pushed the decision", "violet"),
]


def render_pipeline():
    stages = "".join(
        f'<div class="fx-stage fx-anim fx-d{min(i + 1, 4)}"><div class="fx-icon fx-tone-{tone}">{icon(ic)}</div>'
        f'<div class="fx-stage-num">STEP {i + 1:02d}</div><div class="fx-stage-title">{esc(title)}</div>'
        f'<div class="fx-stage-desc">{esc(desc)}</div></div>'
        for i, (ic, title, desc, tone) in enumerate(PIPELINE_STAGES)
    )
    render_html(f'<div class="fx-pipeline">{stages}</div>')


def render_flow(nodes):
    """Horizontal architecture diagram. nodes: list of (icon, title, subtitle)."""
    parts = []
    for i, (ic, title, sub) in enumerate(nodes):
        if i:
            parts.append('<span class="fx-flow-arrow">&rarr;</span>')
        parts.append(
            f'<div class="fx-flow-node"><span class="fx-icon fx-tone-primary" style="width:28px;height:28px">'
            f'{icon(ic, 16)}</span><div>{esc(title)}<small>{esc(sub)}</small></div></div>'
        )
    render_html(f'<div class="fx-card"><div class="fx-flow">{"".join(parts)}</div></div>')


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
MODEL_TYPES = {
    "Logistic Regression": "Linear · probabilistic",
    "Naive Bayes": "Multinomial · generative",
    "SVM": "LinearSVC · max-margin",
}
CARD_METRICS = ["Accuracy", "Precision", "Recall", "F1 Score"]


def render_best_banner(row):
    stats = "".join(
        f'<div class="fx-banner-stat"><b>{pct(row[m])}</b><span>{m}</span></div>'
        for m in CARD_METRICS
    )
    render_html(
        f'<div class="fx-banner fx-anim"><div class="fx-icon fx-tone-success" style="width:52px;height:52px">'
        f'{icon("trophy", 26)}</div><div><div class="fx-banner-label">BEST MODEL · CHOSEN BY CROSS-VALIDATION</div>'
        f'<div class="fx-banner-title">{esc(display_name(row["Algorithm"]))}</div></div>'
        f'<div class="fx-banner-stats">{stats}</div></div>'
    )


def render_model_cards(table, best_name):
    """One card per model. A small TOP tag marks the best value of each metric."""
    best_values = {m: table[m].max() for m in CARD_METRICS}
    time_col = "Model Fit Time (s)" if "Model Fit Time (s)" in table else "Training Time (s)"
    time_label = "Model fit time" if time_col == "Model Fit Time (s)" else "Training time"
    fastest = table[time_col].min()
    cards = []
    for i, row in enumerate(table.to_dict("records")):
        name = row["Algorithm"]
        rows = ""
        for m in CARD_METRICS:
            tag = '<span class="fx-top">TOP</span>' if row[m] == best_values[m] else ""
            rows += f'<div class="fx-metric-row"><span>{m}</span><span>{tag}<b>{pct(row[m])}</b></span></div>'
        time_tag = '<span class="fx-top">FASTEST</span>' if row[time_col] == fastest else ""
        rows += (f'<div class="fx-metric-row"><span>{time_label}</span>'
                 f'<span>{time_tag}<b>{row[time_col]:.2f} s</b></span></div>')
        best = name == best_name
        badge = '<span class="fx-badge">BEST</span>' if best else ""
        cards.append(
            f'<div class="fx-card hover fx-model fx-anim fx-d{i + 1}{" best" if best else ""}">{badge}'
            f'<div class="fx-model-head"><span class="fx-swatch" style="background:{MODEL_COLORS[name]};'
            f'width:12px;height:36px;border-radius:4px"></span><div><div class="fx-model-name">'
            f'{esc(display_name(name))}</div><div class="fx-model-type">{MODEL_TYPES.get(name, "")}</div>'
            f"</div></div>{rows}</div>"
        )
    render_html(f'<div class="fx-grid three">{"".join(cards)}</div>')


def render_table(df, percent_cols=(), number_formats=None, highlight=None, first_col_name=None):
    """Styled HTML table. percent_cols are shown as %, highlight = value of first column to mark."""
    number_formats = number_formats or {}
    cols = list(df.columns)
    head = "".join(
        f'<th class="{"num" if c in percent_cols or c in number_formats else ""}">'
        f'{esc(first_col_name if (i == 0 and first_col_name) else c)}</th>'
        for i, c in enumerate(cols)
    )
    body = ""
    for record in df.to_dict("records"):
        cells = ""
        for c in cols:
            v = record[c]
            if c in percent_cols:
                cells += f'<td class="num">{pct(v)}</td>'
            elif c in number_formats:
                cells += f'<td class="num">{number_formats[c].format(v)}</td>'
            else:
                cells += f"<td>{esc(display_name(v) if c == cols[0] else v)}</td>"
        cls = ' class="hl"' if highlight is not None and record[cols[0]] == highlight else ""
        body += f"<tr{cls}>{cells}</tr>"
    render_html(f'<div class="fx-table-wrap"><table class="fx-table"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


# ---------------------------------------------------------------------------
# Prediction result
# ---------------------------------------------------------------------------
def confidence_ring(value, color):
    """Circular progress ring (SVG). value in 0..1, or None when the model has no probability."""
    radius, stroke = 46, 9
    circumference = 2 * 3.14159 * radius
    if value is None:
        center = '<text x="60" y="58" text-anchor="middle" fill="#94A3B8" font-size="15" font-weight="700">N/A</text>'
        arc = ""
    else:
        offset = circumference * (1 - value)
        center = (f'<text x="60" y="60" text-anchor="middle" fill="#F1F5F9" font-size="20" font-weight="800">'
                  f'{value * 100:.1f}%</text>')
        arc = (f'<circle class="fx-ring-value" cx="60" cy="60" r="{radius}" fill="none" stroke="{color}" '
               f'stroke-width="{stroke}" stroke-linecap="round" stroke-dasharray="{circumference:.1f}" '
               f'stroke-dashoffset="{offset:.1f}" style="--ring-full:{circumference:.1f}" '
               f'transform="rotate(-90 60 60)"/>')
    return (
        f'<svg width="120" height="120" viewBox="0 0 120 120" role="img" aria-label="confidence">'
        f'<circle cx="60" cy="60" r="{radius}" fill="none" stroke="rgba(148,163,184,0.15)" stroke-width="{stroke}"/>'
        f'{arc}{center}<text x="60" y="78" text-anchor="middle" fill="#64748B" font-size="9" '
        f'font-weight="700" letter-spacing="1.5">CONFIDENCE</text></svg>'
    )


def render_prediction_result(analysis):
    """The big result card. `analysis` is the dict stored by ui.data.analyze_article()."""
    result = analysis["result"]
    is_fake = result["label"] == "Fake"
    kind = "fake" if is_fake else "real"
    verdict = "POTENTIALLY FAKE" if is_fake else "LIKELY REAL"
    verdict_icon = icon("alert" if is_fake else "check", 28, 2.2)
    color = "#e66767" if is_fake else "#3987e5"

    if result["probability"] is not None:
        confidence = max(result["probability"].values())
        confidence_text = f"{confidence * 100:.1f}%"
        sub = (f'Model probability: Fake {result["probability"]["Fake"] * 100:.1f}% · '
               f'Real {result["probability"]["Real"] * 100:.1f}%')
    else:
        confidence = None
        confidence_text = f'Score {result["score"]:+.3f}'
        sub = ("Linear SVM gives a decision score instead of a probability "
               "(negative = Fake side, positive = Real side).")

    facts = [
        ("Model used", display_name(analysis["model"])),
        ("Model prediction", result["label"].upper()),
        ("Confidence" if confidence is not None else "Decision score", confidence_text),
        ("Processing status", f'Completed · {analysis["elapsed_ms"]:.0f} ms'),
    ]
    facts_html = "".join(f'<div class="fx-fact"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in facts)
    render_html(
        f'<div class="fx-result {kind} fx-anim"><div class="fx-result-label">ANALYSIS RESULT</div>'
        f'<div class="fx-result-main">{confidence_ring(confidence, color)}<div>'
        f'<div class="fx-verdict {kind}">{verdict_icon}{verdict}</div>'
        f'<div class="fx-verdict-sub">{esc(sub)}</div></div></div>'
        f'<div class="fx-facts">{facts_html}</div></div>'
    )


def render_highlighted_text(content, fake_words, real_words, max_words=220):
    """Show the cleaned article with its most influential words highlighted."""
    fake = {w for w, _ in fake_words}
    real = {w for w, _ in real_words}
    words = content.split()
    shown = []
    for word in words[:max_words]:
        if word in fake:
            shown.append(f'<span class="fx-hl fake">{esc(word)}</span>')
        elif word in real:
            shown.append(f'<span class="fx-hl real">{esc(word)}</span>')
        else:
            shown.append(esc(word))
    more = f' <span class="fx-hint">… (+{len(words) - max_words} more words)</span>' if len(words) > max_words else ""
    legend = ('<div class="fx-legend"><span><span class="fx-hl fake">word</span> pushed towards Fake</span>'
              '<span><span class="fx-hl real">word</span> pushed towards Real</span></div>')
    render_html(f'{legend}<div class="fx-text">{" ".join(shown)}{more}</div>')


def word_and_char_count(title, text):
    combined = f"{title} {text}".strip()
    words = len(re.findall(r"\S+", combined))
    return words, len(combined)


# ---------------------------------------------------------------------------
# Sidebar and footer
# ---------------------------------------------------------------------------
def render_sidebar_brand():
    render_html(
        f'<div class="fx-brand"><div class="fx-brand-logo">{icon("newspaper", 22, 2)}</div>'
        f'<div class="fx-brand-text"><div class="fx-brand-title">FAKE NEWS<br>DETECTION</div>'
        f'<div class="fx-brand-sub">AI ANALYTICS</div></div></div>'
    )


def render_nav_label(text):
    render_html(f'<div class="fx-nav-label">{esc(text)}</div>')


def render_sidebar_footer(models_ready):
    dot = "" if models_ready else " off"
    status = "Models loaded" if models_ready else "Models not trained yet"
    render_html(
        f'<div class="fx-side-footer"><div><span class="fx-status-dot{dot}"></span><b>{status}</b></div>'
        f'<div style="margin-top:8px">TF-IDF · LR · NB · Linear SVM<br>ISOT dataset · scikit-learn</div>'
        f'<div style="margin-top:8px;color:#64748B">B.Tech IT · Machine Learning Project · v2.0</div></div>'
    )


def render_footer():
    render_html(
        '<div class="fx-footer"><span>Fake News Detection Using Machine Learning: '
        'a comparative and explainable approach with cross-dataset evaluation</span>'
        '<span>Predictions reflect training-data patterns, not verified facts.</span></div>'
    )
