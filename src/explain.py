"""Global and Local SHAP explainability utilities for Late Delivery Risk.

Run from project root to export global feature importance:
    python src/explain.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"


def _get_positive_shap_values(shap_vals) -> np.ndarray:
    """Normalize SHAP output format across binary classifiers (RF / XGB / Linear)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def explain_single_order(raw_pipeline, input_df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Compute local SHAP contributions for a single order row."""
    preprocessor = raw_pipeline.named_steps["preprocessor"]
    model = raw_pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(input_df)
    feature_names = preprocessor.get_feature_names_out()

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
    except Exception:
        explainer = shap.Explainer(model, X_transformed)
        shap_values = explainer(X_transformed).values

    pos_vals = _get_positive_shap_values(shap_values)[0]

    # Clean feature prefixes (num__ / cat__) for readable display
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    df_exp = pd.DataFrame(
        {
            "Feature": clean_names,
            "SHAP Impact": pos_vals,
            "Abs Impact": np.abs(pos_vals),
        }
    )
    df_exp = (
        df_exp.sort_values("Abs Impact", ascending=False)
        .head(top_n)
        .drop(columns=["Abs Impact"])
        .reset_index(drop=True)
    )
    return df_exp


def compute_global_importance(sample_size: int = 1000) -> pd.DataFrame:
    """Compute mean absolute SHAP values on a sample of test orders."""
    artifact = joblib.load(MODELS_DIR / "delivery_risk_pipeline.joblib")
    raw_pipeline = artifact["raw_pipeline"]
    feature_cols = artifact["feature_columns"]

    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")[feature_cols]
    sample_df = test_df.sample(n=min(sample_size, len(test_df)), random_state=42)

    preprocessor = raw_pipeline.named_steps["preprocessor"]
    model = raw_pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(sample_df)
    feature_names = [
        n.replace("num__", "").replace("cat__", "")
        for n in preprocessor.get_feature_names_out()
    ]

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
    except Exception:
        explainer = shap.Explainer(model, X_transformed)
        shap_values = explainer(X_transformed).values

    pos_vals = _get_positive_shap_values(shap_values)
    mean_abs = np.abs(pos_vals).mean(axis=0)

    global_df = (
        pd.DataFrame({"Feature": feature_names, "Mean |SHAP|": mean_abs})
        .sort_values("Mean |SHAP|", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    global_df.to_csv(MODELS_DIR / "global_shap_importance.csv", index=False)
    return global_df


if __name__ == "__main__":
    df_global = compute_global_importance()
    print("Top Global SHAP Features:")
    print(df_global.to_string(index=False))