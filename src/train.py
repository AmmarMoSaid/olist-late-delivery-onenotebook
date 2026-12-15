"""Train, tune, calibrate, and evaluate 3 ML algorithms for Late Delivery Risk.

Run from the project root:
    python src/train.py
"""
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    """Create unfitted ColumnTransformer for numeric and categorical columns."""
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            ("cat", Pipeline(steps=cat_steps), cat_cols),
        ]
    )


def find_best_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    """Find probability threshold that maximizes F1-score on validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (
        precisions[:-1] + recalls[:-1] + 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_predictions(
    y_true: pd.Series, y_proba: np.ndarray, threshold: float
) -> dict:
    """Compute imbalanced-aware classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "PR-AUC": round(float(average_precision_score(y_true, y_proba)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_proba)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Brier-Score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "Threshold": round(threshold, 4),
    }


def main():
    train_file = PROCESSED_DIR / "train.csv"
    test_file = PROCESSED_DIR / "test.csv"

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "Processed files not found. Run `python src/data_prep.py` first."
        )

    train_full = pd.read_csv(train_file)
    test_full = pd.read_csv(test_file)

    X_full = train_full.drop(columns=["is_late"])
    y_full = train_full["is_late"]

    X_test = test_full.drop(columns=["is_late"])
    y_test = test_full["is_late"]

    # Validation split (keeps test.csv strictly untouched until final evaluation)
    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_full,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    print(f"Train shape: {X_train.shape} | Val shape: {X_val.shape} | Test shape: {X_test.shape}")
    print(f"Positive class rate: {y_train.mean():.2%} | scale_pos_weight: {scale_pos_weight:.2f}\n")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 3 Distinct Algorithms: Linear, Bagging Ensemble, Gradient Boosting
    model_configs = {
        "Logistic Regression": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(X_train, scale_numeric=True)),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_dist": {
                "model__C": uniform(0.01, 5.0),
                "model__penalty": ["l2"],
            },
            "n_iter": 8,
        },
        "Random Forest": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(X_train, scale_numeric=False)),
                    (
                        "model",
                        RandomForestClassifier(
                            random_state=RANDOM_STATE,
                            class_weight="balanced_subsample",
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_dist": {
                "model__n_estimators": randint(150, 301),
                "model__max_depth": [15, 20, 30, None],
                "model__min_samples_split": randint(2, 15),
                "model__min_samples_leaf": randint(2, 10),
                "model__max_features": ["sqrt", 0.5],
                "model__class_weight": ["balanced", "balanced_subsample"],
            },
            "n_iter": 12,
        },
        "XGBoost": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(X_train, scale_numeric=False)),
                    (
                        "model",
                        XGBClassifier(
                            random_state=RANDOM_STATE,
                            eval_metric="aucpr",
                            scale_pos_weight=scale_pos_weight,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_dist": {
                "model__n_estimators": randint(150, 400),
                "model__max_depth": randint(3, 9),
                "model__learning_rate": uniform(0.02, 0.15),
                "model__subsample": uniform(0.7, 0.3),
                "model__colsample_bytree": uniform(0.7, 0.3),
                "model__reg_lambda": uniform(0.5, 5.0),
                "model__gamma": uniform(0.0, 2.0),
            },
            "n_iter": 15,
        },
    }

    results_rows = []
    best_models = {}

    for name, cfg in model_configs.items():
        print("=" * 60)
        print(f"Training {name}...")

        # 1. Default Baseline
        t0 = time.time()
        base_pipe = cfg["estimator"]
        base_pipe.fit(X_train, y_train)
        base_time = time.time() - t0
        base_proba = base_pipe.predict_proba(X_val)[:, 1]
        base_metrics = evaluate_predictions(y_val, base_proba, threshold=0.50)
        results_rows.append(
            {
                "Model": f"{name} (Baseline)",
                "Stage": "Baseline",
                "Train Time (s)": round(base_time, 2),
                **base_metrics,
            }
        )

        # 2. Hyperparameter Tuning
        t1 = time.time()
        search = RandomizedSearchCV(
            estimator=cfg["estimator"],
            param_distributions=cfg["param_dist"],
            n_iter=cfg["n_iter"],
            scoring="average_precision",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        tune_time = time.time() - t1

        tuned_pipe = search.best_estimator_
        tuned_proba = tuned_pipe.predict_proba(X_val)[:, 1]
        opt_thresh = find_best_threshold(y_val, tuned_proba)
        tuned_metrics = evaluate_predictions(y_val, tuned_proba, threshold=opt_thresh)

        results_rows.append(
            {
                "Model": f"{name} (Tuned)",
                "Stage": "Tuned",
                "Train Time (s)": round(tune_time, 2),
                **tuned_metrics,
            }
        )

        best_models[name] = {
            "pipeline": tuned_pipe,
            "val_pr_auc": tuned_metrics["PR-AUC"],
            "threshold": opt_thresh,
            "best_params": search.best_params_,
        }
        print(
            f"{name} -> Val PR-AUC: {tuned_metrics['PR-AUC']} | "
            f"ROC-AUC: {tuned_metrics['ROC-AUC']} | "
            f"F1 (tuned thresh={opt_thresh:.2f}): {tuned_metrics['F1-Score']}"
        )

    comparison_df = pd.DataFrame(results_rows)
    print("\n" + "=" * 60)
    print("VALIDATION COMPARISON TABLE:")
    print(comparison_df.to_string(index=False))

    # Select Champion Model by Validation PR-AUC
    champion_name = max(best_models, key=lambda k: best_models[k]["val_pr_auc"])
    champion_info = best_models[champion_name]
    champion_pipeline = champion_info["pipeline"]
    print(f"\nChampion Model Selected: {champion_name} (Val PR-AUC: {champion_info['val_pr_auc']})")

    # 3. Probability Calibration on Validation Set (Sigmoid / Platt Scaling)
    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(champion_pipeline),
        method="sigmoid",
    )
    calibrated_model.fit(X_val, y_val)

    cal_val_proba = calibrated_model.predict_proba(X_val)[:, 1]
    cal_threshold = find_best_threshold(y_val, cal_val_proba)

    # 4. Final Unbiased Evaluation on Untouched Test Set
    test_proba = calibrated_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= cal_threshold).astype(int)
    test_metrics = evaluate_predictions(y_test, test_proba, threshold=cal_threshold)

    print("\n" + "=" * 60)
    print(f"FINAL UNTOUCHED TEST SET EVALUATION ({champion_name} - Calibrated):")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, test_pred, digits=4))

    # Save Artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

    artifact = {
        "champion_name": champion_name,
        "raw_pipeline": champion_pipeline,          # Used by SHAP TreeExplainer
        "calibrated_model": calibrated_model,       # Used for calibrated risk probabilities
        "threshold": cal_threshold,
        "feature_columns": X_train.columns.tolist(),
        "numeric_columns": X_train.select_dtypes(include=["number"]).columns.tolist(),
        "categorical_columns": X_train.select_dtypes(exclude=["number"]).columns.tolist(),
        "best_params": champion_info["best_params"],
        "test_metrics": test_metrics,
        "comparison_table": comparison_df.to_dict(orient="records"),
    }

    artifact_path = MODELS_DIR / "delivery_risk_pipeline.joblib"
    joblib.dump(artifact, artifact_path)
    print(f"\nSaved unified production artifact to: {artifact_path}")


if __name__ == "__main__":
    main()