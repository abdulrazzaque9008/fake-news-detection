"""
charts.py - interactive Plotly charts with one consistent dark style.

Every chart is built from real result tables or real model outputs.
"""

import plotly.graph_objects as go
import streamlit as st

from ui.data import display_name
from ui.theme import FAKE_COLOR, MODEL_COLORS, REAL_COLOR, SURFACE

TEXT_COLOR = "#CBD5E1"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
CHART_CONFIG = {"displayModeBar": False, "responsive": True}
METRICS = ["Accuracy", "Precision", "Recall", "F1 Score"]


def _style(fig, height=340, title=None, legend=True):
    fig.update_layout(
        height=height,
        title=dict(text=title, x=0.02, y=0.97, font=dict(size=14, color="#F1F5F9")) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=TEXT_COLOR),
        margin=dict(l=10, r=16, t=(78 if legend else 48) if title else 16, b=10),
        hoverlabel=dict(bgcolor="#1E293B", bordercolor="#334155",
                        font=dict(family="Inter, sans-serif", size=12, color="#F1F5F9")),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=12), bgcolor="rgba(0,0,0,0)", traceorder="normal"),
        bargap=0.3,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=GRID_COLOR, tickfont=dict(size=11))
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=GRID_COLOR, tickfont=dict(size=11))
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, config=CHART_CONFIG, key=key)


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
def metric_dot_plot(table):
    """All four metrics per model. Dots on a zoomed axis show small differences honestly."""
    fig = go.Figure()
    for row in table.to_dict("records"):
        name = row["Algorithm"]
        fig.add_trace(go.Scatter(
            x=[row[m] * 100 for m in METRICS], y=METRICS, mode="markers",
            name=display_name(name),
            marker=dict(size=14, color=MODEL_COLORS[name], line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{display_name(name)}</b><br>%{{y}}: %{{x:.2f}}%<extra></extra>",
        ))
    low = min(table[m].min() for m in METRICS) * 100
    fig.update_xaxes(range=[low - 1, 100], ticksuffix="%", title_text="Score on the test set")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=330, title="Accuracy · Precision · Recall · F1")


def accuracy_bars(table):
    """Accuracy per model, bars start at 0 so lengths are honest; labels give the exact value."""
    names = [display_name(n) for n in table["Algorithm"]]
    values = table["Accuracy"] * 100
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=[MODEL_COLORS[n] for n in table["Algorithm"]], cornerradius=4),
        text=[f"{v:.2f}%" for v in values], textposition="inside", insidetextanchor="end",
        textfont=dict(color="#FFFFFF", size=13),
        hovertemplate="<b>%{y}</b><br>Accuracy: %{x:.2f}%<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=250, title="Test accuracy", legend=False)


def error_bars(table, matrices):
    """Misclassified test articles per model, split by error type (from the confusion matrices)."""
    names, fake_as_real, real_as_fake = [], [], []
    for name in table["Algorithm"]:
        cm = matrices.get(name)
        if cm is None:
            continue
        names.append(display_name(name))
        fake_as_real.append(cm[0][1])
        real_as_fake.append(cm[1][0])
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=fake_as_real, orientation="h", name="Fake predicted as Real",
                         marker=dict(color=FAKE_COLOR, line=dict(color=SURFACE, width=2)),
                         hovertemplate="<b>%{y}</b><br>Fake → Real: %{x}<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=real_as_fake, orientation="h", name="Real predicted as Fake",
                         marker=dict(color=REAL_COLOR, line=dict(color=SURFACE, width=2)),
                         hovertemplate="<b>%{y}</b><br>Real → Fake: %{x}<extra></extra>"))
    totals = [a + b for a, b in zip(fake_as_real, real_as_fake)]
    fig.add_trace(go.Scatter(y=names, x=totals, mode="text", text=[f"  {t} errors" for t in totals],
                             textposition="middle right", showlegend=False, hoverinfo="skip",
                             textfont=dict(color=TEXT_COLOR, size=12)))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, max(totals) * 1.3], title_text="Misclassified test articles")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=290, title="Errors on the test set")


def time_bars(table, column, title, unit_format="{:.3f} s"):
    names = [display_name(n) for n in table["Algorithm"]]
    values = list(table[column])
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=[MODEL_COLORS[n] for n in table["Algorithm"]], cornerradius=4),
        text=[unit_format.format(v) for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:.4f} s<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(values) * 1.35], title_text="seconds")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=250, title=title, legend=False)


def confusion_heatmap(cm, title, height=300):
    """2x2 confusion matrix: rows = actual, columns = predicted. Shows count and row %."""
    labels = ["Fake", "Real"]
    peak = max(max(r) for r in cm) or 1
    text = []
    for i, row in enumerate(cm):
        row_total = sum(row) or 1
        text.append([f"<b>{v:,}</b><br><span style='font-size:11px'>{v / row_total * 100:.1f}% of actual {labels[i]}</span>"
                     for v in row])
    fig = go.Figure(go.Heatmap(
        z=cm, x=[f"Predicted {l}" for l in labels], y=[f"Actual {l}" for l in labels],
        colorscale=[[0, "#16213a"], [0.5, "#1f4f91"], [1, "#3987e5"]], zmin=0, zmax=peak,
        showscale=False, xgap=3, ygap=3,
        text=text, texttemplate="%{text}",
        textfont=dict(size=15, color="#F8FAFC"),
        hovertemplate="%{y} · %{x}<br>%{z:,} articles<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return _style(fig, height=height, title=title, legend=False)


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
def contribution_chart(fake_words, real_words, title="Word contributions for this article"):
    """Diverging bars: negative = pushed towards Fake, positive = pushed towards Real."""
    items = [(w, v) for w, v in fake_words] + [(w, v) for w, v in real_words]
    if not items:
        return None
    items.sort(key=lambda item: item[1])
    words = [w for w, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=values, y=words, orientation="h",
        marker=dict(color=[FAKE_COLOR if v < 0 else REAL_COLOR for v in values], cornerradius=3),
        hovertemplate="<b>%{y}</b><br>contribution %{x:+.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#475569", line_width=1)
    span = max(abs(v) for v in values) * 1.15
    fig.update_xaxes(range=[-span, span], title_text="← towards FAKE      contribution      towards REAL →",
                     zeroline=False)
    fig.update_yaxes(showgrid=False)
    return _style(fig, height=max(300, 26 * len(items) + 90), title=title, legend=False)


def top_words_chart(words_df, side):
    """Global top words for one class. side = 'Fake' or 'Real' (columns of results/top_words.csv)."""
    words = list(words_df[f"{side} word"])
    weights = [abs(v) for v in words_df[f"{side} weight"]]
    color = FAKE_COLOR if side == "Fake" else REAL_COLOR
    fig = go.Figure(go.Bar(
        x=weights, y=words, orientation="h", marker=dict(color=color, cornerradius=3),
        hovertemplate="<b>%{y}</b><br>weight strength %{x:.3f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="Strength (absolute weight)")
    return _style(fig, height=560, title=f"Words pushing towards {side.upper()}", legend=False)


# ---------------------------------------------------------------------------
# Cross-dataset
# ---------------------------------------------------------------------------
def cross_dataset_bars(df):
    """Grouped accuracy bars per test set, with the majority-class baseline as a marker."""
    test_sets = list(dict.fromkeys(df["Test set"]))
    fig = go.Figure()
    for name in dict.fromkeys(df["Algorithm"]):
        sub = df[df["Algorithm"] == name].set_index("Test set")
        values = [sub.loc[t, "Accuracy"] * 100 for t in test_sets]
        fig.add_trace(go.Bar(
            x=test_sets, y=values, name=display_name(name),
            marker=dict(color=MODEL_COLORS[name], cornerradius=4),
            text=[f"{v:.1f}%" for v in values], textposition="outside", cliponaxis=False,
            hovertemplate=f"<b>{display_name(name)}</b><br>%{{x}}<br>Accuracy %{{y:.2f}}%<extra></extra>",
        ))
    baseline = [max(df[df["Test set"] == t]["Fake share"].iloc[0], 1 - df[df["Test set"] == t]["Fake share"].iloc[0]) * 100
                for t in test_sets]
    fig.add_trace(go.Scatter(
        x=test_sets, y=baseline, mode="markers", name="Majority-class baseline",
        marker=dict(symbol="line-ew", size=60, line=dict(color="#F1F5F9", width=3)),
        hovertemplate="%{x}<br>Always guessing the bigger class: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_yaxes(range=[0, 108], ticksuffix="%", title_text="Accuracy")
    fig.update_xaxes(showgrid=False)
    return _style(fig, height=400, title="Accuracy by test set")


# ---------------------------------------------------------------------------
# Optimization (tuning + dimensionality reduction)
# ---------------------------------------------------------------------------
def before_after_chart(df, metric="F1 Score"):
    """Dumbbell chart: test score of the original settings vs the tuned settings, per model."""
    fig = go.Figure()
    for name in dict.fromkeys(df["Algorithm"]):
        sub = df[df["Algorithm"] == name].set_index("Stage")
        before = sub.loc["Before (baseline)", metric] * 100
        after = sub.loc["After (tuned)", metric] * 100
        label = display_name(name)
        fig.add_trace(go.Scatter(x=[before, after], y=[label, label], mode="lines",
                                 line=dict(color="#475569", width=3), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[before], y=[label], mode="markers", name="Before (original settings)",
                                 marker=dict(size=13, color="#94A3B8", line=dict(color=SURFACE, width=2)),
                                 showlegend=name == df["Algorithm"].iloc[0],
                                 hovertemplate=f"<b>{label}</b><br>before: %{{x:.2f}}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=[after], y=[label], mode="markers+text", name="After (tuned)",
                                 marker=dict(size=15, color=MODEL_COLORS[name], line=dict(color=SURFACE, width=2)),
                                 text=[f"{after:.2f}%"], textposition="middle right",
                                 showlegend=name == df["Algorithm"].iloc[0],
                                 hovertemplate=f"<b>{label}</b><br>after: %{{x:.2f}}%<extra></extra>"))
    low = df[metric].min() * 100
    fig.update_xaxes(range=[low - 1, 100.3], ticksuffix="%", title_text=f"Test {metric}")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=290, title=f"Before vs after tuning · test {metric}")


def svd_cv_chart(df):
    """Cross-validated F1 (mean ± std) per variant: baseline, tuned TF-IDF, TF-IDF + TruncatedSVD."""
    def variant_label(row):
        if row["Variant"].startswith("Baseline"):
            return "Original TF-IDF"
        if row["Variant"].startswith("Tuned TF-IDF (no"):
            return "Tuned TF-IDF"
        return f"+ SVD {int(float(row['Components']))}"

    data = df.assign(Label=df.apply(variant_label, axis=1))
    order = list(dict.fromkeys(data["Label"]))
    fig = go.Figure()
    for name in dict.fromkeys(data["Algorithm"]):
        sub = data[data["Algorithm"] == name].set_index("Label").reindex(order)
        fig.add_trace(go.Scatter(
            x=order, y=sub["CV F1"] * 100, mode="markers", name=display_name(name),
            error_y=dict(type="data", array=sub["CV F1 std"] * 100, thickness=1.5, width=4,
                         color=MODEL_COLORS[name]),
            marker=dict(size=13, color=MODEL_COLORS[name], line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{display_name(name)}</b><br>%{{x}}<br>CV F1 %{{y:.2f}}%<extra></extra>",
        ))
    fig.update_layout(scattermode="group", scattergap=0.55)
    low = (data["CV F1"] - data["CV F1 std"]).min() * 100
    fig.update_yaxes(range=[low - 2, 100.5], ticksuffix="%", title_text="5-fold CV F1 (training set)")
    fig.update_xaxes(showgrid=False)
    return _style(fig, height=380, title="Original vs tuned TF-IDF vs TF-IDF + TruncatedSVD")
