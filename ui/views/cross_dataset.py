"""Cross-Dataset Evaluation page: how ISOT-trained models perform on FakeNewsNet."""

import streamlit as st

from ui import charts
from ui import components as ui
from ui.data import display_name, read_result

EXPERIMENTS = {
    "B. Headline-only model": "Headline-only models (like-for-like)",
    "A. Full-article model": "Full-article models (as deployed)",
}
DATASET_INFO = {
    "ISOT test (same dataset)": ("database", "primary", "Held-out ISOT headlines: same sources as training"),
    "FakeNewsNet-Politifact": ("scale", "cyan", "Political claims fact-checked by PolitiFact"),
    "FakeNewsNet-Gossipcop": ("sparkles", "violet", "Celebrity / entertainment news checked by GossipCop"),
}


def _baseline(fake_share):
    return max(fake_share, 1 - fake_share)


def _dataset_cards(df):
    cards = []
    for test_set in dict.fromkeys(df["Test set"]):
        row = df[df["Test set"] == test_set].iloc[0]
        icon_name, tone, desc = DATASET_INFO.get(test_set, ("database", "primary", ""))
        cards.append({
            "value": f"{int(row['Articles']):,}", "label": f"{test_set} headlines", "icon": icon_name,
            "tone": tone, "hint": f"{row['Fake share'] * 100:.1f}% fake · baseline {_baseline(row['Fake share']) * 100:.1f}%",
        })
    ui.render_metric_cards(cards)


def _key_finding(df):
    """Build the summary sentence from the actual numbers in the results table."""
    parts = []
    for test_set in dict.fromkeys(df["Test set"]):
        sub = df[df["Test set"] == test_set]
        best = sub.sort_values("Accuracy", ascending=False).iloc[0]
        base = _baseline(sub["Fake share"].iloc[0])
        below = best["Accuracy"] < base
        verdict = (" (<b>below</b> the majority baseline of {:.1f}%)" if below
                   else " (majority baseline {:.1f}%)").format(base * 100)
        parts.append(f"<b>{test_set}</b>: best {best['Accuracy'] * 100:.1f}% "
                     f"({display_name(best['Algorithm'])}){verdict}")
    return "<br>".join(parts)


def render():
    ui.render_page_header(
        "Research evaluation", "Cross-Dataset Generalization",
        "Evaluate how well models trained on the ISOT dataset perform on other news datasets. "
        "FakeNewsNet's public files contain headlines only, so headline-only models were also trained "
        "on ISOT for a like-for-like comparison.",
    )
    df_all = read_result("cross_dataset_results.csv")
    if df_all is None:
        st.write("")
        ui.render_empty_state("No cross-dataset results",
                              "Run <code>python src/cross_dataset_evaluation.py</code> to create them "
                              "(downloads FakeNewsNet on the first run).", "globe")
        return

    st.write("")
    experiment = st.segmented_control("Experiment", list(EXPERIMENTS), format_func=EXPERIMENTS.get,
                                      default="B. Headline-only model", key="xd_experiment")
    experiment = experiment or "B. Headline-only model"
    df = df_all[df_all["Experiment"] == experiment]

    ui.render_section_header("Test datasets", "Size, class balance and majority-class baseline", "database")
    _dataset_cards(df)

    ui.render_section_header("Model performance", "Accuracy per test set; white line = always guessing the larger class",
                             "chart", "cyan")
    charts.show(charts.cross_dataset_bars(df), key="xd_bars")

    ui.render_section_header("Generalization metrics", "Precision/Recall/F1 for the Real class; Macro F1 averages both classes",
                             "layers", "violet")
    shown = df[["Algorithm", "Test set", "Accuracy", "Precision", "Recall", "F1 Score", "Macro F1"]]
    ui.render_table(shown, percent_cols=["Accuracy", "Precision", "Recall", "F1 Score", "Macro F1"])

    if {"TN", "FP", "FN", "TP"}.issubset(df.columns):
        ui.render_section_header("Confusion matrix", "Pick a test set and model", "grid")
        c1, c2 = st.columns(2)
        test_set = c1.selectbox("Test set", list(dict.fromkeys(df["Test set"])), key="xd_set")
        model = c2.selectbox("Model", list(dict.fromkeys(df["Algorithm"])), format_func=display_name, key="xd_model")
        row = df[(df["Test set"] == test_set) & (df["Algorithm"] == model)].iloc[0]
        cm = [[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]]
        left, right = st.columns([1.1, 1])
        with left:
            charts.show(charts.confusion_heatmap(cm, f"{display_name(model)} · {test_set}", height=320), key="xd_cm")
        with right:
            ui.render_metric_cards([
                {"value": f"{row['Accuracy'] * 100:.1f}%", "label": "Accuracy", "icon": "target", "tone": "primary"},
                {"value": f"{row['Macro F1'] * 100:.1f}%", "label": "Macro F1", "icon": "scale", "tone": "cyan"},
            ])
            st.write("")
            ui.render_callout(
                f"Of {int(row['FN'] + row['TP']):,} real headlines, <b>{int(row['FN']):,}</b> were predicted Fake; "
                f"of {int(row['TN'] + row['FP']):,} fake headlines, <b>{int(row['FP']):,}</b> were predicted Real.",
                kind="info", icon_name="info",
            )
    else:
        ui.render_callout("Confusion-matrix counts are missing. Re-run "
                          "<code>python src/cross_dataset_evaluation.py</code>.", kind="warning", icon_name="alert")

    st.write("")
    ui.render_callout(
        _key_finding(df) + "<br><br>High accuracy on ISOT does not transfer to other sources: the models learned "
        "the <i>style of the ISOT sources</i> rather than a general notion of \"fake\".",
        title="Key finding", kind="success", icon_name="lightbulb",
    )
    ui.render_footer()
