"""Model Comparison page: best-model banner, model cards, charts, confusion matrices, ablation."""

import pandas as pd
import streamlit as st

from ui import charts
from ui import components as ui
from ui.data import (
    best_params,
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
        "tuning procedure (5-fold cross-validation on the training set), so the comparison is fair.",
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
    tab_perf, tab_opt, tab_cm, tab_time, tab_ablation, tab_data = st.tabs(
        ["Metrics", "Optimization", "Confusion matrices", "Training time", "Ablation study", "Data table"]
    )

    with tab_opt:
        _render_optimization()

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
            if "Model Fit Time (s)" in table:
                charts.show(charts.time_bars(table, "Model Fit Time (s)", "Model fit time (classifier only)"),
                            key="cmp_fit")
        with right:
            charts.show(charts.time_bars(table, "Training Time (s)",
                                         "Full pipeline training (cleaning + TF-IDF + model)"), key="cmp_train")
        charts.show(charts.time_bars(table, "Prediction Time (s)",
                                     "Prediction time (whole test set, incl. cleaning + TF-IDF)"), key="cmp_pred")
        st.caption("Model fit time compares the learning algorithms themselves. Full pipeline time also includes "
                   "text cleaning and building the TF-IDF features, which dominate. Times depend on the computer "
                   "and vary slightly between runs.")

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
            number_formats={"Model Fit Time (s)": "{:.3f}", "Training Time (s)": "{:.2f}",
                            "Prediction Time (s)": "{:.3f}"},
            highlight=best["Algorithm"],
        )
        st.download_button("Download results (CSV)", table.to_csv(index=False).encode(),
                           file_name="model_comparison.csv", mime="text/csv", icon=":material/download:")

    ui.render_footer()


def _render_optimization():
    """Before/after tuning, TF-IDF vs TruncatedSVD, and the settings chosen by cross-validation."""
    params = best_params()
    if params is None:
        ui.render_empty_state("Models not tuned yet",
                              "Run <code>python src/tune_models.py</code> and then "
                              "<code>python src/train_all_models.py</code>.", "sparkles")
        return
    ui.render_callout(
        f"All settings were chosen with <b>5-fold stratified cross-validation on the "
        f"{params['training_articles']:,} training articles only</b>. TF-IDF (and SVD) are re-fitted inside "
        "every fold, and the test set was used once, after all choices were made.",
        title="How the models were tuned", kind="info", icon_name="sparkles",
    )

    before_after = read_result("before_after.csv")
    if before_after is not None:
        left, right = st.columns(2)
        with left:
            charts.show(charts.before_after_chart(before_after, "F1 Score"), key="opt_ba_f1")
        with right:
            charts.show(charts.before_after_chart(before_after, "Accuracy"), key="opt_ba_acc")
        ui.render_table(before_after[["Algorithm", "Stage", "Accuracy", "Precision", "Recall", "F1 Score",
                                      "CV F1 (training set)"]],
                        percent_cols=["Accuracy", "Precision", "Recall", "F1 Score", "CV F1 (training set)"])
        st.caption("Before = original TF-IDF and default model settings, retrained on exactly the same "
                   "cleaned data and split, so the difference comes from tuning alone.")

    svd = read_result("svd_comparison.csv")
    if svd is not None:
        st.write("")
        charts.show(charts.svd_cv_chart(svd), key="opt_svd")
        ui.render_callout(
            "<b>Why TruncatedSVD and not PCA?</b> PCA must first centre every feature, which turns the sparse "
            "TF-IDF matrix (over 99% zeros) into a huge dense matrix. TruncatedSVD (Latent Semantic Analysis) "
            "works directly on sparse data. Compressing tens of thousands of word features into a few hundred "
            "components loses the individual-word detail these models rely on, so for each model the variant "
            "with the higher cross-validated F1 was kept.",
            kind="info", icon_name="layers",
        )
        svd_test = read_result("svd_test_results.csv")
        if svd_test is not None:
            st.write("")
            ui.render_table(svd_test, percent_cols=["CV F1", "Accuracy", "Precision", "Recall", "F1 Score"],
                            number_formats={"Features": "{:,}", "Training Time (s)": "{:.1f}"})
            st.caption("Test-set results of both variants (reported only; the choice was made by CV).")

    rows = []
    for name, entry in params["models"].items():
        t = entry["tfidf"]
        rows.append({
            "Model": name,
            "Variant": f"TF-IDF + SVD ({entry['svd_components']})" if entry["svd_components"] else "TF-IDF only",
            "n-grams": "1-2" if list(t.get("ngram_range", [1, 1])) == [1, 2] else "1",
            "Max features": f"{t.get('max_features'):,}" if t.get("max_features") else "all",
            "Stop words": t.get("stop_words") or "kept",
            "Sublinear TF": "yes" if t.get("sublinear_tf") else "no",
            "Model setting": ", ".join(f"{k} = {v}" for k, v in entry["clf"].items()),
            "CV F1": f"{entry['cv_f1_mean'] * 100:.2f}% ± {entry['cv_f1_std'] * 100:.2f}",
        })
    st.write("")
    ui.render_table(pd.DataFrame(rows), highlight=params["best_model"])
    st.caption(f"Best model by cross-validated F1: {display_name(params['best_model'])}.")
