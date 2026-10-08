"""
STEP 13 - Hyperparameter tuning with cross-validation (+ TruncatedSVD comparison)

    python src/tune_models.py            (about 30-40 minutes, needs ~4 GB RAM per job)
    python src/tune_models.py --jobs 1   (slower, for computers with little RAM)

What it does - using ONLY the 80% training set (the test set is never touched here):

  Stage 1  TF-IDF settings x classifier settings, for all three models.
           Every combination is scored with 5-fold stratified cross-validation:
           the training set is cut into 5 parts; each part is used once for validation
           while TF-IDF + model are fitted on the other 4 parts.

  Stage 1b If a model's best classifier setting is at the EDGE of its grid (e.g. the largest C
           tried), the grid is extended in that direction (x3, x10) on that model's best
           TF-IDF setting, so the optimum is not cut off by the grid limits.

  Stage 2  Dimensionality reduction. For each model's best TF-IDF setting we add
           TruncatedSVD (100 / 300 / 500 components) and cross-validate again.

           Why TruncatedSVD and not PCA? PCA first subtracts the mean of every feature
           ("centering"). That turns the sparse TF-IDF matrix (99.7% zeros) into a dense
           31,000 x 200,000 matrix (~50 GB). TruncatedSVD computes the same kind of
           projection WITHOUT centering, works directly on sparse data, and is the
           standard method for text (it is called Latent Semantic Analysis, LSA).

  Decision For each model we keep whichever variant (TF-IDF only, or TF-IDF + SVD)
           has the higher mean cross-validated F1-score. The best model overall is the
           one with the highest cross-validated F1. The test set plays no role in any choice.

Outputs:
    results/tuning_cv_results.csv  every setting tried, mean and std of each metric
    results/svd_comparison.csv     TF-IDF only vs TF-IDF + TruncatedSVD, per model
    results/best_params.json       chosen settings (read by train_all_models.py)
    results/final_cv.csv           5-fold CV of the final pipelines (sanity check)

Implementation note: running sklearn's GridSearchCV once per model would re-fit the same
TF-IDF vectorizer for every classifier setting. Here each (TF-IDF setting, fold) is fitted
ONCE and all classifier settings of all three models are evaluated on it. The procedure and
results are the same as grid search with cross-validation, but several times faster.
"""

import argparse
import json
import time
from datetime import date

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_validate
from sklearn.preprocessing import MinMaxScaler, Normalizer

from data_utils import BASELINE_TFIDF_PARAMS, RANDOM_STATE, RESULTS_DIR, create_vectorizer, prepare_dataset, split_frame
from pipelines import BEST_PARAMS_FILE, MODEL_MODULES, _tfidf_from_json, build_pipeline, describe

N_FOLDS = 5

# TF-IDF settings to try. The first entry is the original (baseline) configuration.
TFIDF_GRID = [dict(BASELINE_TFIDF_PARAMS)] + list(ParameterGrid({
    "ngram_range": [(1, 1), (1, 2)],      # single words only, or words + word pairs ("white house")
    "max_features": [50000, 200000],      # vocabulary size
    "stop_words": ["english", None],      # remove very common words, or keep them
    "sublinear_tf": [False, True],        # use 1 + log(count) instead of the raw count
    "min_df": [2],                        # ignore words that occur in only one article
}))
SVD_COMPONENTS = [100, 300, 500]


def _scores(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}


def _key(params):
    """Stable text form of a parameter dict (used to group results)."""
    return json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in sorted(params.items())})


def _fit_classifiers(names, X_train, y_train, X_val, y_val, base_row, grids=None):
    rows = []
    for name in names:
        grid = (grids or {}).get(name, MODEL_MODULES[name].PARAM_GRID)
        for params in ParameterGrid(grid):
            model = MODEL_MODULES[name].build_model(**params).fit(X_train, y_train)
            rows.append({**base_row, "model": name, "clf": _key(params),
                         **_scores(y_val, model.predict(X_val))})
    return rows


def run_fold(tfidf_params, fold, train_idx, val_idx, texts, labels, names, svd=False, grids=None):
    """Fit TF-IDF (and optionally SVD) on the training part of one fold, score all classifier settings."""
    vectorizer = create_vectorizer(**tfidf_params)
    X_train = vectorizer.fit_transform(texts[train_idx])     # fitted on the training folds only
    X_val = vectorizer.transform(texts[val_idx])
    y_train, y_val = labels[train_idx], labels[val_idx]
    base = {"tfidf": _key(tfidf_params), "fold": fold}

    if not svd:
        return _fit_classifiers(names, X_train, y_train, X_val, y_val, {**base, "svd_components": 0}, grids)

    # One SVD with the largest size; its first k components approximate a k-component SVD
    # (components are sorted by importance), so all sizes are scored from a single fit.
    reducer = TruncatedSVD(n_components=max(SVD_COMPONENTS), random_state=RANDOM_STATE).fit(X_train)
    Z_train, Z_val = reducer.transform(X_train), reducer.transform(X_val)
    rows = []
    for k in SVD_COMPONENTS:
        A, B = Normalizer().transform(Z_train[:, :k]), Normalizer().transform(Z_val[:, :k])
        for name in names:
            A_m, B_m = A, B
            if name == "Naive Bayes":   # MultinomialNB needs non-negative inputs
                scaler = MinMaxScaler(clip=True).fit(A)
                A_m, B_m = scaler.transform(A), scaler.transform(B)
            rows += _fit_classifiers([name], A_m, y_train, B_m, y_val, {**base, "svd_components": k})
    return rows


def extended_grid(name, best_clf):
    """Values beyond the grid edge for every parameter whose best value is the smallest/largest tried.

    Returns a parameter grid (other parameters fixed at their best value), or None if
    no best value lies on the edge of the grid.
    """
    grid, at_edge = {}, False
    for param, values in MODEL_MODULES[name].PARAM_GRID.items():
        best_value = best_clf[param]
        if best_value == max(values):
            grid[param], at_edge = [float(f"{best_value * 3:.3g}"), float(f"{best_value * 10:.3g}")], True
        elif best_value == min(values):
            grid[param], at_edge = [float(f"{best_value / 3:.3g}"), float(f"{best_value / 10:.3g}")], True
        else:
            grid[param] = [best_value]
    return grid if at_edge else None


def summarise(rows):
    df = pd.DataFrame(rows)
    metrics = ["accuracy", "precision", "recall", "f1"]
    grouped = df.groupby(["model", "tfidf", "svd_components", "clf"])[metrics]
    summary = grouped.mean().add_prefix("cv_").add_suffix("_mean").join(
        grouped.std().add_prefix("cv_").add_suffix("_std")).reset_index()
    return summary.sort_values(["model", "cv_f1_mean"], ascending=[True, False])


def best_row(summary, model, svd=None):
    sub = summary[summary["model"] == model]
    if svd is not None:
        sub = sub[(sub["svd_components"] > 0) if svd else (sub["svd_components"] == 0)]
    return sub.sort_values(["cv_f1_mean", "cv_accuracy_mean"], ascending=False).iloc[0]


def main():
    parser = argparse.ArgumentParser(description="Tune TF-IDF + models with cross-validation")
    parser.add_argument("--jobs", type=int, default=2, help="parallel jobs (each needs ~4 GB RAM)")
    parser.add_argument("--quick", action="store_true",
                        help="tiny smoke test (2 settings, 2 folds) to check the code runs; results not meaningful")
    args = parser.parse_args()
    global N_FOLDS, TFIDF_GRID, SVD_COMPONENTS
    if args.quick:
        N_FOLDS, TFIDF_GRID, SVD_COMPONENTS = 2, TFIDF_GRID[:2], [20, 50]

    data = prepare_dataset()
    train, _test = split_frame(data)            # the test part is NOT used anywhere in this script
    texts = train["content"].to_numpy(dtype=object)
    labels = train["label"].to_numpy()
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(texts, labels))
    names = list(MODEL_MODULES)
    print(f"\nTuning on {len(train)} training articles with {N_FOLDS}-fold stratified CV, "
          f"{len(TFIDF_GRID)} TF-IDF settings, {args.jobs} parallel jobs")

    # ---------------- Stage 1: TF-IDF x classifier settings ----------------
    start = time.time()
    tasks = [(cfg, f, tr, va) for cfg in TFIDF_GRID for f, (tr, va) in enumerate(folds)]
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_fold)(cfg, f, tr, va, texts, labels, names) for cfg, f, tr, va in tasks)
    stage1_rows = [row for rows in results for row in rows]
    stage1 = summarise(stage1_rows)
    print(f"Stage 1 done in {(time.time() - start) / 60:.1f} min")

    # ---------------- Stage 1b: extend the grid where the best value is at its edge ----------------
    start = time.time()
    extension = {}
    for name in names:
        best = best_row(stage1, name)
        grid = extended_grid(name, json.loads(best["clf"]))
        if grid:
            extension.setdefault(best["tfidf"], {})[name] = grid
            print(f"  {name}: best {best['clf']} is at the edge of the grid -> also trying {grid}")
    if extension:
        results = Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(run_fold)(_tfidf_from_json(json.loads(tfidf)), f, tr, va, texts, labels,
                              list(grids), grids=grids)
            for tfidf, grids in extension.items() for f, (tr, va) in enumerate(folds))
        stage1 = summarise(stage1_rows + [row for rows in results for row in rows])
    print(f"Stage 1b done in {(time.time() - start) / 60:.1f} min")

    # ---------------- Stage 2: + TruncatedSVD on each model's best TF-IDF ----------------
    start = time.time()
    best_tfidf = {name: best_row(stage1, name)["tfidf"] for name in names}
    groups = {}
    for name, tfidf in best_tfidf.items():
        groups.setdefault(tfidf, []).append(name)
    svd_jobs = max(1, min(args.jobs, 3))
    results = Parallel(n_jobs=svd_jobs, verbose=5)(
        delayed(run_fold)(_tfidf_from_json(json.loads(tfidf)), f, tr, va, texts, labels, group, svd=True)
        for tfidf, group in groups.items() for f, (tr, va) in enumerate(folds))
    stage2 = summarise([row for rows in results for row in rows])
    print(f"Stage 2 done in {(time.time() - start) / 60:.1f} min")

    summary = pd.concat([stage1, stage2], ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary.round(5).to_csv(RESULTS_DIR / "tuning_cv_results.csv", index=False)

    # ---------------- Decisions (cross-validation only) ----------------
    best = {"selection_metric": f"mean {N_FOLDS}-fold stratified CV F1 on the training set "
                                "(test set not used)",
            "created": date.today().isoformat(), "training_articles": len(train), "models": {}}
    comparison = []
    for name in names:
        base_key = _key(BASELINE_TFIDF_PARAMS)
        baseline = summary[(summary["model"] == name) & (summary["tfidf"] == base_key)
                           & (summary["svd_components"] == 0)
                           & (summary["clf"] == _key(MODEL_MODULES[name].BASELINE_PARAMS))].iloc[0]
        no_svd, with_svd = best_row(summary, name, svd=False), best_row(summary, name, svd=True)
        chosen = with_svd if with_svd["cv_f1_mean"] > no_svd["cv_f1_mean"] else no_svd
        best["models"][name] = {
            "tfidf": json.loads(chosen["tfidf"]), "clf": json.loads(chosen["clf"]),
            "svd_components": int(chosen["svd_components"]) or None,
            "cv_f1_mean": round(chosen["cv_f1_mean"], 5), "cv_f1_std": round(chosen["cv_f1_std"], 5),
            "cv_accuracy_mean": round(chosen["cv_accuracy_mean"], 5),
            "baseline_cv_f1_mean": round(baseline["cv_f1_mean"], 5),
        }
        comparison.append({"Algorithm": name, "Variant": "Baseline (original TF-IDF, default parameters)",
                           "Components": "-", "CV F1": baseline["cv_f1_mean"], "CV F1 std": baseline["cv_f1_std"],
                           "CV Accuracy": baseline["cv_accuracy_mean"], "Settings": "original"})
        comparison.append({"Algorithm": name, "Variant": "Tuned TF-IDF (no reduction)", "Components": "-",
                           "CV F1": no_svd["cv_f1_mean"], "CV F1 std": no_svd["cv_f1_std"],
                           "CV Accuracy": no_svd["cv_accuracy_mean"], "Settings": no_svd["clf"]})
        for k in SVD_COMPONENTS:
            row = summary[(summary["model"] == name) & (summary["svd_components"] == k)]
            row = row.sort_values("cv_f1_mean", ascending=False).iloc[0]
            comparison.append({"Algorithm": name, "Variant": "Tuned TF-IDF + TruncatedSVD", "Components": k,
                               "CV F1": row["cv_f1_mean"], "CV F1 std": row["cv_f1_std"],
                               "CV Accuracy": row["cv_accuracy_mean"], "Settings": row["clf"]})
    pd.DataFrame(comparison).round(5).to_csv(RESULTS_DIR / "svd_comparison.csv", index=False)

    best["best_model"] = max(best["models"], key=lambda n: best["models"][n]["cv_f1_mean"])
    BEST_PARAMS_FILE.write_text(json.dumps(best, indent=2))

    # ---------------- Sanity check: CV of the exact final pipelines ----------------
    print("\nCross-validating the final pipelines (preprocessing + TF-IDF + model, refit per fold)...")
    from pipelines import tuned_spec
    final_rows = []
    for name in names:
        spec, _ = tuned_spec(name)
        cv = cross_validate(build_pipeline(name, spec), train[["title", "text"]], train["label"],
                            cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
                            scoring=["accuracy", "precision", "recall", "f1"], n_jobs=min(args.jobs, N_FOLDS))
        final_rows.append({"Algorithm": name, "Settings": describe(spec),
                           **{f"CV {m.title()}": cv[f"test_{m}"].mean() for m in ["accuracy", "precision", "recall", "f1"]},
                           "CV F1 std": cv["test_f1"].std()})
    pd.DataFrame(final_rows).round(5).to_csv(RESULTS_DIR / "final_cv.csv", index=False)

    print("\n" + "=" * 78)
    for name in names:
        m = best["models"][name]
        variant = f"TF-IDF + TruncatedSVD({m['svd_components']})" if m["svd_components"] else "TF-IDF only"
        print(f"{name:<20} CV F1 {m['baseline_cv_f1_mean'] * 100:6.2f}% (baseline) -> "
              f"{m['cv_f1_mean'] * 100:6.2f}% ± {m['cv_f1_std'] * 100:.2f}  [{variant}]")
        print(f"{'':<20} {describe(tuned_spec(name)[0])}")
    print(f"\nBest model (by cross-validated F1): {best['best_model']}")
    print(f"Saved {BEST_PARAMS_FILE.relative_to(RESULTS_DIR.parent)} - now run: python src/train_all_models.py")


if __name__ == "__main__":
    main()
