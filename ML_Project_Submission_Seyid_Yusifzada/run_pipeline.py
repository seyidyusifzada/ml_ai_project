"""
Entry-point script to reproduce all results and figures for:
End-to-End Machine Learning Study — Predicting Severe Social Media Addiction
Student: Seyid Yusifzada | Group: M636i
"""

import json
import numpy as np

from src.pipeline import (
    RANDOM_STATE,
    analyze_best_model,
    load_data,
    run_eda,
    run_imbalance_study,
    setup_directories,
    split_data,
    train_and_compare_models,
)


def main() -> None:
    np.random.seed(RANDOM_STATE)
    setup_directories(fig_dir="figures", res_dir="results")

    print("[1/5] Loading Social Media Addiction & Mental Wellbeing dataset...")
    X, y = load_data("data/social_media_addiction_mental_wellbeing.csv")
    X_train_val, X_train, X_val, X_test, y_train_val, y_train, y_val, y_test = split_data(X, y, seed=RANDOM_STATE)
    print(f"      Loaded {len(X)} rows (Train_val={len(X_train_val)}, Test={len(X_test)}, Severe rate={y.mean():.4f})")

    print("[2/5] Running exploratory analysis on training partition...")
    eda_summary = run_eda(X_train, y_train, fig_dir="figures")

    print("[3/5] Tuning & comparing baselines + 5 model families via 5-fold Stratified CV...")
    comp_df, tuned_models, cv = train_and_compare_models(
        X_train_val, y_train_val, eda_summary["num_cols"], eda_summary["cat_cols"], seed=RANDOM_STATE
    )
    comp_df.to_csv("results/model_comparison.csv", index=False)
    print(comp_df[["Model", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_mean"]].to_string(index=False))

    non_dummy = comp_df[~comp_df["Model"].str.startswith("Baseline: Dummy")]
    best_model_name = non_dummy.iloc[0]["Model"]
    best_model = tuned_models[best_model_name]

    print(f"[4/5] Running learning curve, feature importance, single-use test eval & error analysis ({best_model_name})...")
    test_summary = analyze_best_model(
        best_model_name,
        best_model,
        X_train_val,
        y_train_val,
        X_test,
        y_test,
        eda_summary["num_cols"],
        eda_summary["cat_cols"],
        cv,
        fig_dir="figures",
        seed=RANDOM_STATE,
    )
    print(
        f"      Test PR-AUC={test_summary['test_pr_auc']:.4f} | "
        f"ROC-AUC={test_summary['test_roc_auc']:.4f} | "
        f"F1={test_summary['test_f1']:.4f} | F2={test_summary['test_f2']:.4f}"
    )

    print("[5/5] Running Twist 1: Imbalance Study...")
    best_c = tuned_models["Logistic Regression (L2)"].named_steps["clf"].C
    imb_df, best_thresh = run_imbalance_study(
        X_train_val,
        y_train_val,
        eda_summary["num_cols"],
        eda_summary["cat_cols"],
        best_c,
        cv,
        fig_dir="figures",
        seed=RANDOM_STATE,
    )
    imb_df.to_csv("results/imbalance_study.csv", index=False)
    print(imb_df.to_string(index=False))

    full_summary = {
        "student": "Seyid Yusifzada",
        "group": "M636i",
        "random_state": RANDOM_STATE,
        "eda": eda_summary,
        "test_evaluation": test_summary,
        "imbalance_best_threshold": best_thresh,
    }
    with open("results/final_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print("\nDone! Figures saved in ./figures/ and tables/metrics saved in ./results/.")


if __name__ == "__main__":
    main()
