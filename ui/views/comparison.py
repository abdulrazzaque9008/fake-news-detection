"""Model Comparison page: best-model banner, model cards, charts, confusion matrices, ablation."""

import streamlit as st

from ui import charts
from ui import components as ui
from ui.data import (
    best_model_row,
    comparison_table,
    confusion_matrix_for,
    dataset_summary,
    display_name,
    read_result,
)

PERCENT = ["Accuracy", "Precision", "Recall", "F1 Score"]


def render():
    ui.render_page_header(
        "Analytics dashboard", "Model Comparison",
        "All three models use the same cleaned data, the same 80/20 train/test split and the same "
        "TF-IDF features, so the comparison is fair.",
    )
    table = comparison_table()
    if table is None:
        ui.render_empty_state("No results yet",
                              "Run <code>python src/train_all_models.py</code> to create the comparison.", "chart")
        return

    best = best_model_row(table)
    summary = dataset_summary()
    st.write("")
    ui.render_best_banner(best)
    if summary:
        st.caption(f"Trained on {int(summary['Training articles']):,} articles · evaluated on "
                   f"{int(summary['Testing articles']):,} unseen test articles · "
                   "Precision, Recall and F1 are reported for the Real class.")

    ui.render_section_header("Model scorecards", "TOP marks the best value of each metric", "cpu")
    ui.render_model_cards(table, best["Algorithm"])

    matrices = {name: confusion_matrix_for(name) for name in table["Algorithm"]}

    ui.render_section_header("Performance analysis", "Hover over any chart for exact values", "chart", "cyan")
    tab_perf, tab_cm, tab_time, tab_ablation, tab_data = st.tabs(
        ["Metrics", "Confusion matrices", "Training time", "Ablation study", "Data table"]
    )

    with tab_perf:
        left, right = st.columns(2)
        with left:
            charts.show(charts.metric_dot_plot(table), key="cmp_dots")
        with right:
            charts.show(charts.accuracy_bars(table), key="cmp_acc")
        if all(m is not None for m in matrices.values()):
            charts.show(charts.error_bars(table, matrices), key="cmp_err")
        st.caption("The metric dots use a zoomed axis because all scores lie close together; "
                   "the accuracy bars start at 0 %.")

    with tab_cm:
        if any(m is None for m in matrices.values()):
            ui.render_empty_state("Confusion matrices not found",
                                  "Run <code>python src/evaluate_models.py</code> to create "
                                  "<code>results/confusion_matrices.csv</code>.", "grid")
        else:
            columns = st.columns(3)
            for column, name in zip(columns, table["Algorithm"]):
                with column:
                    charts.show(charts.confusion_heatmap(matrices[name], display_name(name)), key=f"cm_{name}")
            st.caption("Rows = actual class, columns = predicted class. The diagonal holds the correct "
                       "predictions; the percentage is relative to the actual class.")

    with tab_time:
        left, right = st.columns(2)
        with left:
            charts.show(charts.time_bars(table, "Training Time (s)", "Training time"), key="cmp_train")
        with right:
            charts.show(charts.time_bars(table, "Prediction Time (s)",
                                         "Prediction time (whole test set)"), key="cmp_pred")
        st.caption("Times were measured during training and depend on the computer; they vary slightly "
                   "between runs.")

    with tab_ablation:
        ablation = read_result("pipeline_ablation.csv")
        if ablation is None:
            ui.render_empty_state("No ablation results",
                                  "Run <code>python src/pipeline_ablation.py</code> to create them.", "layers")
        else:
            pivot = ablation.pivot(index="Setting", columns="Algorithm", values="Accuracy").reset_index()
            ui.render_table(pivot, percent_cols=[c for c in pivot.columns if c != "Setting"])
            st.caption("Accuracy when each pipeline fix is added one at a time. The largest drop comes from "
                       "removing the '(Reuters)' tag, which was a shortcut to the label.")

    with tab_data:
        ui.render_table(
            table, percent_cols=PERCENT,
            number_formats={"Training Time (s)": "{:.3f}", "Prediction Time (s)": "{:.4f}"},
            highlight=best["Algorithm"],
        )
        st.download_button("Download results (CSV)", table.to_csv(index=False).encode(),
                           file_name="model_comparison.csv", mime="text/csv", icon=":material/download:")

    ui.render_footer()
