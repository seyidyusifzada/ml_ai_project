"""
Modular End-to-End Machine Learning Pipeline:
Predicting Severe Social Media Addiction & Imbalance Study.
Student: Seyid Yusifzada | Group: M636i
"""

import os
import warnings
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def setup_directories(fig_dir: str = "figures", res_dir: str = "results") -> None:
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def load_data(csv_path: str = "data/social_media_addiction_mental_wellbeing.csv") -> Tuple[pd.DataFrame, pd.Series]:
    """Load dataset and define binary target: Severe Addiction (1) vs Non-Severe (0)."""
    df = pd.read_csv(csv_path)
    y = (df["Addiction_Level"] == "Severe").astype(int)
    y.name = "severe_addiction"
    # Drop unique identifier (User_ID) and composite co-outcome (Mental_Wellbeing_Score)
    X = df.drop(columns=["User_ID", "Addiction_Level", "Mental_Wellbeing_Score"])
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series, seed: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create 80% train_val (n=1,200) and 20% single-use hold-out test set (n=300)."""
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=seed
    )
    return X_train_val, X_train, X_val, X_test, y_train_val, y_train, y_val, y_test


def run_eda(X_train: pd.DataFrame, y_train: pd.Series, fig_dir: str = "figures") -> Dict:
    """Perform exploratory analysis strictly on X_train to prevent test leakage."""
    eda_df = X_train.copy()
    eda_df["severe_addiction"] = y_train.values

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    key_num = [
        "Age",
        "Daily_Usage_Hours",
        "Notifications_Per_Day",
        "FOMO_Score",
        "Anxiety_Score",
        "Sleep_Hours",
        "Productivity_Loss_Score",
        "Screen_Free_Time_Hrs",
    ]
    summary_stats = X_train[key_num].describe().T[["mean", "std", "min", "50%", "max"]].round(2)
    cut_rates = eda_df.groupby("Failed_To_Cut_Back", dropna=False)["severe_addiction"].mean().sort_values(ascending=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    cut_labels = [str(idx) if pd.notna(idx) else "Missing" for idx in cut_rates.index]
    sns.barplot(x=cut_labels, y=cut_rates.values, palette=["#C44E52", "#4C72B0", "#8C8C8C"], ax=axes[0, 0])
    axes[0, 0].set_title("Severe Addiction Rate by 'Failed To Cut Back' (Train)")
    axes[0, 0].set_ylabel("Proportion Severe (1)")

    sns.boxplot(data=eda_df, x="severe_addiction", y="Daily_Usage_Hours", palette=["#4C72B0", "#C44E52"], ax=axes[0, 1])
    axes[0, 1].set_title("Daily Social Media Usage Hours by Class (Train)")
    axes[0, 1].set_xticklabels(["Non-Severe (0)", "Severe (1)"])

    sns.scatterplot(
        data=eda_df,
        x="FOMO_Score",
        y="Sleep_Hours",
        hue="severe_addiction",
        palette={0: "#4C72B0", 1: "#C44E52"},
        alpha=0.6,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("FOMO Score vs. Sleep Hours by Class (Train)")

    corr = X_train[key_num].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 1])
    axes[1, 1].set_title("Correlation Matrix of Key Behavioral Features (Train)")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_eda_overview.png"), dpi=200)
    plt.close(fig)

    return {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "summary_stats": summary_stats.to_dict(orient="index"),
        "failed_to_cut_back_rates": {str(k): round(float(v), 4) for k, v in cut_rates.items()},
    }


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    num_t = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_t = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_t, num_cols),
        ("cat", cat_t, cat_cols),
    ])


def evaluate_cv(estimator, name: str, X_data: pd.DataFrame, y_data: pd.Series, cv: StratifiedKFold) -> Dict:
    scoring_metrics = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}
    row = {"Model": name}
    for label, metric in scoring_metrics.items():
        scores = cross_val_score(estimator, X_data, y_data, cv=cv, scoring=metric, n_jobs=-1)
        row[f"{label}_mean"] = round(float(scores.mean()), 4)
        row[f"{label}_std"] = round(float(scores.std()), 4)
    return row


def train_and_compare_models(
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    num_cols,
    cat_cols,
    seed: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], StratifiedKFold]:
    """Evaluate baselines and tune 6 classifiers spanning 5 distinct model families."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    results = [
        evaluate_cv(
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", DummyClassifier(strategy="stratified", random_state=seed))]),
            "Baseline: Dummy (Stratified)",
            X_train_val,
            y_train_val,
            cv,
        ),
        evaluate_cv(
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))]),
            "Baseline: Logistic Regression (C=1)",
            X_train_val,
            y_train_val,
            cv,
        ),
    ]

    model_specs = [
        (
            "Logistic Regression (L2)",
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]),
            {"clf__C": np.logspace(-3, 2, 16)},
        ),
        (
            "K-Nearest Neighbors",
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [5, 11, 21, 31, 45], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]},
        ),
        (
            "SVM (RBF)",
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", SVC(kernel="rbf", probability=True, random_state=seed))]),
            {"clf__C": np.logspace(-1, 1.5, 8), "clf__gamma": ["scale", 0.005, 0.01, 0.03]},
        ),
        (
            "Decision Tree",
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", DecisionTreeClassifier(random_state=seed))]),
            {"clf__max_depth": [2, 3, 4, 5, 7, None], "clf__min_samples_leaf": [5, 10, 20, 30]},
        ),
        (
            "Random Forest",
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=-1))]),
            {"clf__max_depth": [4, 6, 8, None], "clf__min_samples_leaf": [2, 5, 10], "clf__max_features": ["sqrt", 0.4]},
        ),
        (
            "Gradient Boosting",
            Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", GradientBoostingClassifier(random_state=seed))]),
            {"clf__n_estimators": [50, 100, 150], "clf__learning_rate": [0.03, 0.05, 0.1], "clf__max_depth": [2, 3]},
        ),
    ]

    tuned_models = {}
    for name, pipe, param_grid in model_specs:
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="average_precision",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train_val, y_train_val)
        tuned_models[name] = search.best_estimator_
        row = evaluate_cv(search.best_estimator_, name, X_train_val, y_train_val, cv)
        row["best_params"] = str(search.best_params_)
        results.append(row)

    comp_df = pd.DataFrame(results).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    return comp_df, tuned_models, cv


def analyze_best_model(
    best_model_name: str,
    best_model: Pipeline,
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    num_cols,
    cat_cols,
    cv: StratifiedKFold,
    fig_dir: str = "figures",
    seed: int = RANDOM_STATE,
) -> Dict:
    """Compute learning curve, feature importance, single-use test metrics, and error analysis."""
    train_sizes, train_scores, val_scores = learning_curve(
        best_model,
        X_train_val,
        y_train_val,
        cv=cv,
        scoring="average_precision",
        train_sizes=np.linspace(0.2, 1.0, 6),
        n_jobs=-1,
        random_state=seed,
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, "o-", label="Training PR-AUC")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.plot(train_sizes, val_mean, "s-", label="CV Validation PR-AUC")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)
    ax.set_title(f"Learning Curve — {best_model_name}")
    ax.set_xlabel("Training Set Size (samples)")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_learning_curve.png"), dpi=200)
    plt.close(fig)

    best_model.fit(X_train_val, y_train_val)
    ohe_names = best_model.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols)
    feat_names = np.concatenate([num_cols, ohe_names])

    clf_step = best_model.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        importances = clf_step.feature_importances_
        imp_label = "Feature Importance"
    elif hasattr(clf_step, "coef_"):
        importances = np.abs(clf_step.coef_[0])
        imp_label = "|Coefficient|"
    else:
        perm = permutation_importance(
            best_model, X_train_val, y_train_val, n_repeats=15, random_state=seed, scoring="average_precision"
        )
        importances = perm.importances_mean
        imp_label = "Permutation Importance"

    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=imp_df, x="importance", y="feature", palette="mako", ax=ax)
    ax.set_title(f"Top 15 Features ({imp_label}) — {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_feature_importance.png"), dpi=200)
    plt.close(fig)

    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_preds, display_labels=["Non-Severe (0)", "Severe (1)"], cmap="Blues", ax=ax
    )
    ax.set_title(f"Test Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_test_confusion_matrix.png"), dpi=200)
    plt.close(fig)

    err_df = X_test.copy()
    err_df["y_true"] = y_test.values
    err_df["y_prob_severe"] = test_probs
    err_df["y_pred"] = test_preds
    err_df["error_type"] = np.select(
        [
            (err_df["y_true"] == 0) & (err_df["y_pred"] == 1),
            (err_df["y_true"] == 1) & (err_df["y_pred"] == 0),
        ],
        ["False Positive (Non-Severe flagged Severe)", "False Negative (Severe missed)"],
        default="Correct",
    )

    return {
        "best_model": best_model_name,
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_f1": round(float(f1_score(y_test, test_preds)), 4),
        "test_f2": round(float(fbeta_score(y_test, test_preds, beta=2)), 4),
        "classification_report": classification_report(
            y_test, test_preds, target_names=["Non-Severe (0)", "Severe (1)"], digits=4
        ),
        "error_counts": err_df["error_type"].value_counts().to_dict(),
        "error_feature_means": err_df.groupby("error_type")[
            ["Daily_Usage_Hours", "FOMO_Score", "Anxiety_Score", "Sleep_Hours", "y_prob_severe"]
        ]
        .mean()
        .round(2)
        .to_dict(orient="index"),
        "top_features": imp_df.round(4).to_dict(orient="records"),
        "learning_curve": {
            "train_sizes": train_sizes.tolist(),
            "train_pr_auc_mean": np.round(train_mean, 4).tolist(),
            "val_pr_auc_mean": np.round(val_mean, 4).tolist(),
        },
    }


def run_imbalance_study(
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    num_cols,
    cat_cols,
    best_c: float,
    cv: StratifiedKFold,
    fig_dir: str = "figures",
    seed: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, float]:
    """Twist 1: Compare class weights, inside-fold random undersampling, and OOF threshold tuning."""
    records = []

    std_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", LogisticRegression(C=best_c, max_iter=1000, random_state=seed)),
    ])
    bal_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=seed)),
    ])

    for label, pipe in [
        (f"Standard (C={best_c:.3f}, t=0.50)", std_pipe),
        (f"Class-Weighted (C={best_c:.3f}, t=0.50)", bal_pipe),
    ]:
        pr, f1, f2, rec, prec = [], [], [], [], []
        for tr_idx, va_idx in cv.split(X_train_val, y_train_val):
            pipe.fit(X_train_val.iloc[tr_idx], y_train_val.iloc[tr_idx])
            probs = pipe.predict_proba(X_train_val.iloc[va_idx])[:, 1]
            preds = (probs >= 0.50).astype(int)
            yv = y_train_val.iloc[va_idx]
            pr.append(average_precision_score(yv, probs))
            f1.append(f1_score(yv, preds))
            f2.append(fbeta_score(yv, preds, beta=2))
            rec.append(recall_score(yv, preds))
            prec.append(precision_score(yv, preds, zero_division=0))
        records.append({
            "Strategy": label,
            "PR_AUC": f"{np.mean(pr):.4f} ± {np.std(pr):.4f}",
            "F1": f"{np.mean(f1):.4f} ± {np.std(f1):.4f}",
            "F2": f"{np.mean(f2):.4f} ± {np.std(f2):.4f}",
            "Recall": round(float(np.mean(rec)), 4),
            "Precision": round(float(np.mean(prec)), 4),
        })

    pr, f1, f2, rec, prec = [], [], [], [], []
    for tr_idx, va_idx in cv.split(X_train_val, y_train_val):
        prep_local = build_preprocessor(num_cols, cat_cols)
        X_tr_proc = prep_local.fit_transform(X_train_val.iloc[tr_idx])
        y_tr_arr = np.asarray(y_train_val.iloc[tr_idx])

        maj_idx = np.where(y_tr_arr == 0)[0]
        min_idx = np.where(y_tr_arr == 1)[0]
        maj_down = resample(maj_idx, replace=False, n_samples=len(min_idx), random_state=seed)
        keep_idx = np.concatenate([maj_down, min_idx])

        clf_local = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
        clf_local.fit(X_tr_proc[keep_idx], y_tr_arr[keep_idx])

        probs = clf_local.predict_proba(prep_local.transform(X_train_val.iloc[va_idx]))[:, 1]
        preds = (probs >= 0.50).astype(int)
        yv = y_train_val.iloc[va_idx]
        pr.append(average_precision_score(yv, probs))
        f1.append(f1_score(yv, preds))
        f2.append(fbeta_score(yv, preds, beta=2))
        rec.append(recall_score(yv, preds))
        prec.append(precision_score(yv, preds, zero_division=0))

    records.append({
        "Strategy": "Random Undersampling (t=0.50)",
        "PR_AUC": f"{np.mean(pr):.4f} ± {np.std(pr):.4f}",
        "F1": f"{np.mean(f1):.4f} ± {np.std(f1):.4f}",
        "F2": f"{np.mean(f2):.4f} ± {np.std(f2):.4f}",
        "Recall": round(float(np.mean(rec)), 4),
        "Precision": round(float(np.mean(prec)), 4),
    })

    oof_probs = np.zeros(len(y_train_val))
    for tr_idx, va_idx in cv.split(X_train_val, y_train_val):
        std_pipe.fit(X_train_val.iloc[tr_idx], y_train_val.iloc[tr_idx])
        oof_probs[va_idx] = std_pipe.predict_proba(X_train_val.iloc[va_idx])[:, 1]

    thresholds = np.linspace(0.10, 0.80, 71)
    f2_scores = [fbeta_score(y_train_val, (oof_probs >= t).astype(int), beta=2) for t in thresholds]
    best_thresh = round(float(thresholds[int(np.argmax(f2_scores))]), 2)

    pr, f1, f2, rec, prec = [], [], [], [], []
    for tr_idx, va_idx in cv.split(X_train_val, y_train_val):
        std_pipe.fit(X_train_val.iloc[tr_idx], y_train_val.iloc[tr_idx])
        probs = std_pipe.predict_proba(X_train_val.iloc[va_idx])[:, 1]
        preds = (probs >= best_thresh).astype(int)
        yv = y_train_val.iloc[va_idx]
        pr.append(average_precision_score(yv, probs))
        f1.append(f1_score(yv, preds))
        f2.append(fbeta_score(yv, preds, beta=2))
        rec.append(recall_score(yv, preds))
        prec.append(precision_score(yv, preds, zero_division=0))

    records.append({
        "Strategy": f"Threshold Tuned (t={best_thresh:.2f})",
        "PR_AUC": f"{np.mean(pr):.4f} ± {np.std(pr):.4f}",
        "F1": f"{np.mean(f1):.4f} ± {np.std(f1):.4f}",
        "F2": f"{np.mean(f2):.4f} ± {np.std(f2):.4f}",
        "Recall": round(float(np.mean(rec)), 4),
        "Precision": round(float(np.mean(prec)), 4),
    })

    prec_curve, rec_curve, _ = precision_recall_curve(y_train_val, oof_probs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(rec_curve, prec_curve, color="tab:blue")
    axes[0].set_xlabel("Recall (Severe Addiction)")
    axes[0].set_ylabel("Precision (Severe Addiction)")
    axes[0].set_title("Out-of-Fold Precision-Recall Curve")

    axes[1].plot(thresholds, f2_scores, color="tab:orange")
    axes[1].axvline(best_thresh, color="red", linestyle="--", label=f"Best t = {best_thresh:.2f}")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("F2-Score")
    axes[1].set_title("Threshold vs. F2-Score (OOF)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_imbalance_threshold.png"), dpi=200)
    plt.close(fig)

    return pd.DataFrame(records), best_thresh
