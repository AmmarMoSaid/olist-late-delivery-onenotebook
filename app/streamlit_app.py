"""Step 08 — Streamlit Operations Dashboard for Olist Late Delivery Risk Predictor.

Adapted specifically to the team's unified pipeline schema (18 purchase-time features),
Platt/Sigmoid-calibrated champion model (`models/delivery_risk_pipeline.joblib`),
and SHAP explainability workflow (`src/explain.py`).

Launch locally from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_PATH = MODELS_DIR / "delivery_risk_pipeline.joblib"
GLOBAL_SHAP_CSV = MODELS_DIR / "global_shap_importance.csv"
COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"
SAMPLE_CSV_PATH = DATA_DIR / "sample_orders_queue.csv"

HISTORICAL_BASE_RATE = 0.0677  # 6.77% late-delivery prevalence in Olist training set

HUMAN_LABELS: dict[str, str] = {
    "purchase_hour": "Purchase Hour (0–23)",
    "purchase_dayofweek": "Purchase Day of Week (0=Mon..6=Sun)",
    "purchase_month": "Purchase Month (1–12)",
    "estimated_delivery_days": "Promised Delivery Window (days)",
    "avg_shipping_limit_days": "Seller Shipping Deadline (days)",
    "customer_state": "Customer State",
    "seller_state": "Seller State",
    "product_category": "Product Category",
    "payment_type": "Payment Method",
    "total_items": "Total Items in Order",
    "total_price": "Total Items Price (BRL)",
    "total_freight": "Total Shipping Freight (BRL)",
    "payment_value": "Total Payment Value (BRL)",
    "payment_installments": "Payment Installments",
    "avg_product_weight_g": "Avg Product Weight (g)",
    "avg_product_length_cm": "Avg Parcel Length (cm)",
    "avg_product_height_cm": "Avg Parcel Height (cm)",
    "avg_product_width_cm": "Avg Parcel Width (cm)",
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "purchase_hour": (0.0, 23.0),
    "purchase_dayofweek": (0.0, 6.0),
    "purchase_month": (1.0, 12.0),
    "estimated_delivery_days": (0.5, 365.0),
    "avg_shipping_limit_days": (0.2, 365.0),
    "total_items": (1.0, 200.0),
    "total_price": (0.1, 200000.0),
    "total_freight": (0.0, 50000.0),
    "payment_value": (0.1, 250000.0),
    "payment_installments": (1.0, 48.0),
    "avg_product_weight_g": (1.0, 200000.0),
    "avg_product_length_cm": (1.0, 300.0),
    "avg_product_height_cm": (1.0, 300.0),
    "avg_product_width_cm": (1.0, 300.0),
}

PRESETS: dict[str, dict | None] = {
    "Custom Manual Input": None,
    "High-Risk: Interstate Peak Corridor (SP -> RJ, March Backlog)": {
        "purchase_date": dt.date(2018, 3, 12),
        "purchase_hour": 15,
        "seller_state": "SP",
        "customer_state": "RJ",
        "estimated_delivery_days": 18.0,
        "avg_shipping_limit_days": 6.0,
        "product_category": "bed_bath_table",
        "total_items": 1,
        "total_price": 52.90,
        "total_freight": 17.62,
        "payment_value": 70.52,
        "payment_type": "credit_card",
        "payment_installments": 2,
        "avg_product_weight_g": 1200.0,
        "avg_product_length_cm": 35.0,
        "avg_product_height_cm": 12.0,
        "avg_product_width_cm": 28.0,
    },
    "High-Risk: Long-Haul Northeast Boleto (SP -> AL, Tight Buffer)": {
        "purchase_date": dt.date(2018, 2, 19),
        "purchase_hour": 20,
        "seller_state": "SP",
        "customer_state": "AL",
        "estimated_delivery_days": 16.0,
        "avg_shipping_limit_days": 7.0,
        "product_category": "computers_accessories",
        "total_items": 1,
        "total_price": 189.90,
        "total_freight": 48.00,
        "payment_value": 237.90,
        "payment_type": "boleto",
        "payment_installments": 1,
        "avg_product_weight_g": 2800.0,
        "avg_product_length_cm": 32.0,
        "avg_product_height_cm": 18.0,
        "avg_product_width_cm": 24.0,
    },
    "Low-Risk: Local Intra-State Parcel (SP -> SP, Generous SLA)": {
        "purchase_date": dt.date(2018, 6, 18),
        "purchase_hour": 14,
        "seller_state": "SP",
        "customer_state": "SP",
        "estimated_delivery_days": 14.0,
        "avg_shipping_limit_days": 5.0,
        "product_category": "health_beauty",
        "total_items": 1,
        "total_price": 79.90,
        "total_freight": 9.50,
        "payment_value": 89.40,
        "payment_type": "credit_card",
        "payment_installments": 2,
        "avg_product_weight_g": 450.0,
        "avg_product_length_cm": 20.0,
        "avg_product_height_cm": 10.0,
        "avg_product_width_cm": 15.0,
    },
}

st.set_page_config(
    page_title="Olist Late Delivery Risk Predictor",
    page_icon="📦",
    layout="wide",
)


def verify_pipeline_schema(raw_pipeline, expected_cols: list[str]) -> tuple[bool, str]:
    """Confirm the fitted ColumnTransformer expects the exact same schema as the app."""
    try:
        preprocessor = raw_pipeline.named_steps["preprocessor"]
        pipeline_cols: list[str] = []
        for _, _, cols in preprocessor.transformers_:
            if isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
                pipeline_cols.extend(list(cols))
        missing = [c for c in expected_cols if c not in pipeline_cols]
        extra = [c for c in pipeline_cols if c not in expected_cols]
        if not missing and not extra and len(expected_cols) == len(pipeline_cols):
            return (
                True,
                f"Schema verified: all {len(expected_cols)} purchase-time features match the fitted pipeline.",
            )
        return (
            False,
            f"Schema mismatch! Missing: {missing} | Extra in pipeline: {extra}",
        )
    except Exception as exc:
        return False, f"Could not verify pipeline schema: {exc}"


def extract_valid_categories(raw_pipeline, cat_cols: list[str]) -> dict[str, list[str]]:
    """Extract learned category lists directly from the fitted OneHotEncoder."""
    preprocessor = raw_pipeline.named_steps["preprocessor"]
    cat_pipe = preprocessor.named_transformers_["cat"]
    encoder = cat_pipe.named_steps["encoder"]
    valid: dict[str, list[str]] = {}
    for col, cats in zip(cat_cols, encoder.categories_):
        valid[col] = sorted([str(v) for v in cats if pd.notna(v)])
    return valid


@st.cache_resource
def load_production_assets():
    """Load the saved calibrated artifact, cached SHAP explainer, and reference tables."""
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {ARTIFACT_PATH}. "
            "Run `notebooks/02_modeling_xai.ipynb` or `python src/train.py` first."
        )

    artifact = joblib.load(ARTIFACT_PATH)
    raw_pipeline = artifact["raw_pipeline"]
    calibrated_model = artifact["calibrated_model"]
    feature_cols: list[str] = list(artifact["feature_columns"])
    num_cols: list[str] = list(artifact["numeric_columns"])
    cat_cols: list[str] = list(artifact["categorical_columns"])

    schema_ok, schema_msg = verify_pipeline_schema(raw_pipeline, feature_cols)
    valid_categories = extract_valid_categories(raw_pipeline, cat_cols)

    # Cache SHAP explainer once so single-order explanations stay fast in the UI
    estimator = raw_pipeline.named_steps["model"]
    try:
        shap_explainer = shap.TreeExplainer(estimator)
    except Exception:
        shap_explainer = None

    global_shap_df = pd.read_csv(GLOBAL_SHAP_CSV) if GLOBAL_SHAP_CSV.exists() else pd.DataFrame()
    comparison_df = (
        pd.read_csv(COMPARISON_CSV)
        if COMPARISON_CSV.exists()
        else pd.DataFrame(artifact.get("comparison_table", []))
    )

    return (
        artifact,
        raw_pipeline,
        calibrated_model,
        feature_cols,
        num_cols,
        cat_cols,
        valid_categories,
        shap_explainer,
        schema_ok,
        schema_msg,
        global_shap_df,
        comparison_df,
    )


def validate_and_prepare_orders(
    df_in: pd.DataFrame,
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    valid_categories: dict[str, list[str]],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate required columns, types, ranges, missing entries, and unseen categories."""
    errors: list[str] = []
    warnings_list: list[str] = []

    if df_in is None or df_in.empty:
        return pd.DataFrame(), ["Input table is empty — provide at least one order row."], []

    df = df_in.copy()

    # Optional convenience: derive purchase_hour / dayofweek / month from order_purchase_timestamp if provided
    temporal_cols = {"purchase_hour", "purchase_dayofweek", "purchase_month"}
    if not temporal_cols.issubset(df.columns) and "order_purchase_timestamp" in df.columns:
        ts = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
        if ts.isna().any():
            errors.append(
                f"`order_purchase_timestamp` contains {int(ts.isna().sum())} unparseable date/time value(s)."
            )
        else:
            df["purchase_hour"] = ts.dt.hour
            df["purchase_dayofweek"] = ts.dt.dayofweek
            df["purchase_month"] = ts.dt.month

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing {len(missing_cols)} required feature column(s): {', '.join(missing_cols)}"
        )
        return df, errors, warnings_list

    # Check missing / null entries before coercion
    null_counts = df[feature_cols].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        null_summary = ", ".join(f"{col} ({cnt})" for col, cnt in cols_with_nulls.items())
        warnings_list.append(
            f"Missing values detected in: {null_summary}. "
            "The pipeline's training-fitted SimpleImputer (median/mode) will safely impute them."
        )

    # Validate numeric types & physical/logical bounds
    for col in num_cols:
        orig_na = df[col].isna()
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad_type_mask = coerced.isna() & (~orig_na)
        if bad_type_mask.any():
            bad_rows = (np.flatnonzero(bad_type_mask.to_numpy()) + 1).tolist()[:5]
            errors.append(
                f"Column `{col}` contains non-numeric text in row(s) {bad_rows}."
            )
            continue

        df[col] = coerced
        if col in NUMERIC_BOUNDS:
            lo, hi = NUMERIC_BOUNDS[col]
            non_null = coerced.dropna()
            out_mask = (non_null < lo) | (non_null > hi)
            if out_mask.any():
                errors.append(
                    f"Column `{col}` has {int(out_mask.sum())} value(s) outside allowed range [{lo}, {hi}]."
                )

    # Validate categorical strings & check unknown categories
    for col in cat_cols:
        non_null_mask = df[col].notna()
        cleaned = df.loc[non_null_mask, col].astype(str).str.strip()
        empty_str_mask = cleaned == ""
        if empty_str_mask.any():
            errors.append(f"Column `{col}` contains empty/blank text entries.")
        df.loc[non_null_mask, col] = cleaned

        known_set = set(valid_categories.get(col, []))
        if known_set:
            unseen = sorted(set(cleaned.unique()) - known_set - {""})
            if unseen:
                warnings_list.append(
                    f"Column `{col}` contains unseen category value(s): {unseen[:5]}. "
                    "Handled safely via `OneHotEncoder(handle_unknown='ignore')`."
                )

    if not errors:
        # Domain consistency warnings (non-blocking)
        tight_mask = df["avg_shipping_limit_days"] >= df["estimated_delivery_days"]
        if tight_mask.any():
            warnings_list.append(
                f"{int(tight_mask.sum())} order(s) have `avg_shipping_limit_days >= estimated_delivery_days` "
                "(zero or negative carrier transit buffer after seller handoff)."
            )
        underpay_mask = df["payment_value"] + 0.01 < df["total_price"]
        if underpay_mask.any():
            warnings_list.append(
                f"{int(underpay_mask.sum())} order(s) have `payment_value < total_price` "
                "(possible partial voucher/discount split)."
            )

    return df, errors, warnings_list


def _normalize_positive_shap(shap_vals) -> np.ndarray:
    """Normalize SHAP output format across binary classifiers (RF / XGB / Linear)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def format_encoded_feature(clean_name: str, order_row: pd.Series, cat_cols: list[str]) -> tuple[str, str]:
    """Map an encoded feature name (e.g., `customer_state_RJ`) to a readable label and raw order value."""
    if clean_name in order_row.index:
        val = order_row[clean_name]
        label = HUMAN_LABELS.get(clean_name, clean_name)
        if isinstance(val, (float, np.floating)):
            val_str = f"{val:.2f}" if not float(val).is_integer() else f"{int(val)}"
        else:
            val_str = str(val)
        return label, val_str

    for c_col in cat_cols:
        prefix = f"{c_col}_"
        if clean_name.startswith(prefix):
            cat_target = clean_name[len(prefix):]
            actual_val = str(order_row[c_col])
            match_tag = "Yes" if actual_val == cat_target else f"No (is {actual_val})"
            label = f"{HUMAN_LABELS.get(c_col, c_col)} = {cat_target}"
            return label, match_tag

    return clean_name, "—"


def compute_local_explanation(
    raw_pipeline,
    calibrated_model,
    shap_explainer,
    input_df: pd.DataFrame,
    cat_cols: list[str],
    top_k: int = 8,
) -> tuple[float, pd.DataFrame]:
    """Compute calibrated late-delivery probability and top local SHAP drivers for one order."""
    cal_prob = float(calibrated_model.predict_proba(input_df)[0, 1])

    preprocessor = raw_pipeline.named_steps["preprocessor"]
    estimator = raw_pipeline.named_steps["model"]
    X_trans = preprocessor.transform(input_df)
    clean_names = [
        n.replace("num__", "").replace("cat__", "")
        for n in preprocessor.get_feature_names_out()
    ]

    if shap_explainer is not None:
        raw_shap = shap_explainer.shap_values(X_trans)
        pos_vals = _normalize_positive_shap(raw_shap)[0]
    else:
        exp = shap.Explainer(estimator, X_trans)
        pos_vals = _normalize_positive_shap(exp(X_trans).values)[0]

    order_row = input_df.iloc[0]
    human_feats = []
    order_vals = []
    for cname in clean_names:
        h_label, o_val = format_encoded_feature(cname, order_row, cat_cols)
        human_feats.append(h_label)
        order_vals.append(o_val)

    drivers_df = pd.DataFrame(
        {
            "encoded_feature": clean_names,
            "human_feature": human_feats,
            "order_value": order_vals,
            "shap_impact": pos_vals,
            "abs_impact": np.abs(pos_vals),
            "direction": np.where(pos_vals >= 0, "⬆️ Increases Late Risk", "⬇️ Reduces Late Risk"),
        }
    )
    drivers_df = (
        drivers_df.sort_values("abs_impact", ascending=False)
        .head(top_k)
        .drop(columns=["abs_impact"])
        .reset_index(drop=True)
    )
    return cal_prob, drivers_df


def classify_risk_tier(prob: float, thr_high: float, thr_watch: float) -> tuple[str, str, str]:
    """Map calibrated probability to operational tier using validation-calibrated cutoffs."""
    if prob >= thr_high:
        return (
            "HIGH RISK — Priority Triage",
            "🔴",
            "Expedite seller handoff reminder, assign priority carrier tracking, or widen checkout ETA.",
        )
    if prob >= thr_watch:
        return (
            "MODERATE RISK — Proactive Watch",
            "🟠",
            "Monitor seller dispatch before shipping deadline; send proactive tracking update if delayed.",
        )
    return (
        "LOW RISK — Standard Fulfilment",
        "🟢",
        "Standard automated fulfilment workflow; no manual intervention needed.",
    )


def plot_local_shap_figure(drivers_df: pd.DataFrame, cal_prob: float, base_prob: float):
    """Render a horizontal bar chart of top local SHAP feature contributions."""
    plot_d = drivers_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    colors = ["#dc2626" if v > 0 else "#16a34a" for v in plot_d["shap_impact"]]
    labels = [f"{r['human_feature']} [{r['order_value']}]" for _, r in plot_d.iterrows()]
    ax.barh(labels, plot_d["shap_impact"], color=colors, edgecolor="#1e293b", alpha=0.9)
    ax.axvline(0.0, color="#0f172a", lw=1.1)
    ax.set_xlabel("Local SHAP Contribution (+ pushes toward Late, - pushes toward On-Time)")
    ax.set_title(
        f"Local SHAP Drivers — Calibrated Late Risk {cal_prob:.1%} (vs. {base_prob:.1%} Base Rate)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


# ==============================================================================
# LOAD ASSETS & SIDEBAR CONFIGURATION
# ==============================================================================
try:
    (
        artifact,
        raw_pipeline,
        calibrated_model,
        FEATURE_COLS,
        NUM_COLS,
        CAT_COLS,
        VALID_CATEGORIES,
        shap_explainer,
        schema_ok,
        schema_msg,
        global_shap_df,
        comparison_df,
    ) = load_production_assets()
except Exception as load_err:
    st.error(f"Failed to load production model assets: {load_err}")
    st.stop()

champion_name = str(artifact.get("champion_name", "Champion Model"))
test_metrics = artifact.get("test_metrics", {})
thr_f1 = float(artifact.get("threshold", 0.1432))
thr_watch = round(max(HISTORICAL_BASE_RATE, thr_f1 * 0.65), 4)

st.title("📦 Olist Late Delivery Risk Predictor")
st.caption(
    "Purchase-Time Operations Decision-Support Dashboard · "
    f"Champion: **Tuned & Sigmoid-Calibrated {champion_name}** · "
    f"Pipeline Schema ({len(FEATURE_COLS)} features): {'✅ Verified' if schema_ok else '❌ Mismatch'}"
)

with st.sidebar:
    st.header("⚙️ Operating Policy")
    policy_choice = st.radio(
        "Queue Alert Threshold Policy",
        options=[
            f"Balanced F1-Optimal ({thr_f1:.1%})",
            f"Proactive Watch Cutoff ({thr_watch:.1%})",
            "Custom Threshold",
        ],
        index=0,
    )
    if policy_choice.startswith("Balanced"):
        active_thresh = thr_f1
    elif policy_choice.startswith("Proactive"):
        active_thresh = thr_watch
    else:
        active_thresh = st.slider(
            "Custom Calibrated Probability Cutoff",
            min_value=0.02,
            max_value=0.60,
            value=float(round(thr_f1, 2)),
            step=0.01,
        )

    st.divider()
    st.markdown("### 📊 Untouched Test Benchmarks")
    pr_auc_val = float(test_metrics.get("PR-AUC", 0.0))
    roc_auc_val = float(test_metrics.get("ROC-AUC", 0.0))
    brier_val = float(test_metrics.get("Brier-Score", 0.0))
    lift = pr_auc_val / HISTORICAL_BASE_RATE if HISTORICAL_BASE_RATE > 0 else 0.0

    st.metric(
        f"Test PR-AUC (vs {HISTORICAL_BASE_RATE:.4f} base)",
        f"{pr_auc_val:.4f}",
        f"{lift:.2f}x Lift",
    )
    st.metric("Test ROC-AUC", f"{roc_auc_val:.4f}")
    st.metric("Test Brier Score (Calibrated)", f"{brier_val:.4f}")
    st.divider()
    st.info(
        "**Decision-Support Only:** Scores are Sigmoid-calibrated probability estimates "
        "for proactive logistics follow-up. Never use to auto-cancel orders or penalize sellers/regions."
    )

tab_single, tab_batch, tab_insights = st.tabs(
    [
        "🔍 Single-Order Risk & Local SHAP",
        "📋 Batch CSV Operations Queue",
        "🧠 Global XAI, Models & Limitations",
    ]
)

# ==============================================================================
# TAB 1: SINGLE-ORDER PREDICTOR & LOCAL SHAP
# ==============================================================================
with tab_single:
    st.subheader("Simulate or Score a Newly Placed Order at Checkout")
    preset_name = st.selectbox("Load Quick Order Scenario Preset", list(PRESETS.keys()), index=1)
    preset = PRESETS[preset_name]

    seller_states = VALID_CATEGORIES.get("seller_state", ["SP", "RJ", "MG", "PR"])
    customer_states = VALID_CATEGORIES.get("customer_state", ["SP", "RJ", "MG", "AL"])
    categories = VALID_CATEGORIES.get("product_category", ["bed_bath_table", "health_beauty"])
    pay_types = VALID_CATEGORIES.get("payment_type", ["credit_card", "boleto", "voucher", "debit_card"])

    def _safe_idx(options: list[str], target: str, fallback: int = 0) -> int:
        return options.index(target) if target in options else fallback

    def_s = preset["seller_state"] if preset else "SP"
    def_c = preset["customer_state"] if preset else "RJ"
    def_cat = preset["product_category"] if preset else "health_beauty"
    def_pay = preset["payment_type"] if preset else "credit_card"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1. Route & Purchase Timing**")
        s_state = st.selectbox("Seller State", seller_states, index=_safe_idx(seller_states, def_s))
        c_state = st.selectbox("Customer State", customer_states, index=_safe_idx(customer_states, def_c))
        p_date = st.date_input(
            "Order Purchase Date",
            value=preset["purchase_date"] if preset else dt.date(2018, 6, 18),
        )
        p_hour = st.slider(
            "Purchase Hour (0–23)",
            min_value=0,
            max_value=23,
            value=int(preset["purchase_hour"]) if preset else 14,
        )
        p_month = int(p_date.month)
        p_dow = int(p_date.weekday())
        st.caption(f"Derived Timing → `purchase_month = {p_month}` · `purchase_dayofweek = {p_dow}` ({p_date.strftime('%A')})")

    with c2:
        st.markdown("**2. SLA Windows & Payment**")
        est_days = st.number_input(
            "Promised Delivery Window (`estimated_delivery_days`)",
            min_value=1.0,
            max_value=180.0,
            value=float(preset["estimated_delivery_days"]) if preset else 20.0,
            step=1.0,
        )
        ship_days = st.number_input(
            "Seller Shipping Deadline (`avg_shipping_limit_days`)",
            min_value=0.5,
            max_value=120.0,
            value=float(preset["avg_shipping_limit_days"]) if preset else 6.0,
            step=0.5,
        )
        pay_type = st.selectbox(
            "Payment Method (`payment_type`)",
            pay_types,
            index=_safe_idx(pay_types, def_pay),
        )
        installments = st.number_input(
            "Payment Installments (`payment_installments`)",
            min_value=1,
            max_value=36,
            value=int(preset["payment_installments"]) if preset else 2,
        )
        tot_price = st.number_input(
            "Total Items Price — BRL (`total_price`)",
            min_value=0.5,
            max_value=100000.0,
            value=float(preset["total_price"]) if preset else 120.0,
            step=5.0,
        )
        tot_freight = st.number_input(
            "Total Shipping Freight — BRL (`total_freight`)",
            min_value=0.0,
            max_value=25000.0,
            value=float(preset["total_freight"]) if preset else 18.5,
            step=2.0,
        )
        default_pay_val = round(float(tot_price + tot_freight), 2)
        pay_value = st.number_input(
            "Total Payment Value — BRL (`payment_value`)",
            min_value=0.5,
            max_value=125000.0,
            value=default_pay_val,
            step=5.0,
        )

    with c3:
        st.markdown("**3. Product Category & Parcel Dimensions**")
        cat = st.selectbox(
            "Product Category (`product_category`)",
            categories,
            index=_safe_idx(categories, def_cat),
        )
        n_items = st.number_input(
            "Total Items (`total_items`)",
            min_value=1,
            max_value=100,
            value=int(preset["total_items"]) if preset else 1,
        )
        avg_weight = st.number_input(
            "Avg Product Weight — g (`avg_product_weight_g`)",
            min_value=1.0,
            max_value=100000.0,
            value=float(preset["avg_product_weight_g"]) if preset else 900.0,
            step=50.0,
        )
        avg_len = st.number_input(
            "Avg Parcel Length — cm (`avg_product_length_cm`)",
            min_value=1.0,
            max_value=200.0,
            value=float(preset["avg_product_length_cm"]) if preset else 25.0,
            step=1.0,
        )
        avg_h = st.number_input(
            "Avg Parcel Height — cm (`avg_product_height_cm`)",
            min_value=1.0,
            max_value=200.0,
            value=float(preset["avg_product_height_cm"]) if preset else 13.0,
            step=1.0,
        )
        avg_w = st.number_input(
            "Avg Parcel Width — cm (`avg_product_width_cm`)",
            min_value=1.0,
            max_value=200.0,
            value=float(preset["avg_product_width_cm"]) if preset else 20.0,
            step=1.0,
        )

    single_raw = pd.DataFrame(
        [
            {
                "purchase_hour": int(p_hour),
                "purchase_dayofweek": int(p_dow),
                "purchase_month": int(p_month),
                "estimated_delivery_days": float(est_days),
                "customer_state": c_state,
                "total_items": int(n_items),
                "total_price": float(tot_price),
                "total_freight": float(tot_freight),
                "avg_product_weight_g": float(avg_weight),
                "avg_product_length_cm": float(avg_len),
                "avg_product_height_cm": float(avg_h),
                "avg_product_width_cm": float(avg_w),
                "avg_shipping_limit_days": float(ship_days),
                "product_category": cat,
                "seller_state": s_state,
                "payment_value": float(pay_value),
                "payment_installments": int(installments),
                "payment_type": pay_type,
            }
        ]
    )[FEATURE_COLS]

    valid_df, errs, warns = validate_and_prepare_orders(
        single_raw, FEATURE_COLS, NUM_COLS, CAT_COLS, VALID_CATEGORIES
    )

    if errs:
        for e in errs:
            st.error(f"Input Validation Error: {e}")
    else:
        for w in warns:
            st.warning(w)

        cal_prob, drivers_df = compute_local_explanation(
            raw_pipeline,
            calibrated_model,
            shap_explainer,
            valid_df[FEATURE_COLS],
            CAT_COLS,
            top_k=8,
        )
        tier_label, tier_icon, action_text = classify_risk_tier(cal_prob, thr_f1, thr_watch)
        flagged = cal_prob >= active_thresh

        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Calibrated Late-Delivery Probability",
            f"{cal_prob:.1%}",
            f"{(cal_prob - HISTORICAL_BASE_RATE) * 100:+.1f} pp vs 6.8% base",
            delta_color="inverse",
        )
        k2.metric("Risk Tier", f"{tier_icon} {tier_label.split('—')[0].strip()}")
        k3.metric("Carrier Transit Buffer", f"{est_days - ship_days:.1f} days")
        k4.metric(
            "Active Policy Decision",
            "🚨 FLAG IN QUEUE" if flagged else "✅ PASS",
            f"Cutoff {active_thresh:.1%}",
        )

        st.info(f"**Recommended Operational Action:** {action_text}")

        left_col, right_col = st.columns([1.25, 1.0])
        with left_col:
            fig = plot_local_shap_figure(drivers_df, cal_prob, HISTORICAL_BASE_RATE)
            st.pyplot(fig, clear_figure=True)

        with right_col:
            st.markdown("**Top Order-Specific SHAP Drivers (Plain Language)**")
            show_tbl = drivers_df[["human_feature", "order_value", "shap_impact", "direction"]].copy()
            show_tbl["shap_impact"] = show_tbl["shap_impact"].map(lambda v: f"{v:+.4f}")
            show_tbl.columns = ["Factor", "Order Value", "SHAP Impact", "Effect"]
            st.dataframe(show_tbl, width="stretch", hide_index=True)

            st.markdown("**What-If ETA Buffer Simulator** *(adjusting promised delivery window)*")
            sim_rows = []
            for extra_d in (0, 3, 5, 7, 10):
                sim_in = valid_df[FEATURE_COLS].copy()
                sim_in["estimated_delivery_days"] = float(est_days + extra_d)
                sim_p = float(calibrated_model.predict_proba(sim_in)[0, 1])
                sim_rows.append(
                    {
                        "Promised Window": f"{est_days + extra_d:.0f} d (+{extra_d}d)",
                        "Carrier Buffer": f"{est_days + extra_d - ship_days:.1f} d",
                        "Calibrated Late Risk": f"{sim_p:.1%}",
                        "Queue Status": "🚨 Flagged" if sim_p >= active_thresh else "✅ Pass",
                    }
                )
            st.dataframe(pd.DataFrame(sim_rows), width="stretch", hide_index=True)


# ==============================================================================
# TAB 2: BATCH CSV OPERATIONS QUEUE
# ==============================================================================
with tab_batch:
    st.subheader("📋 Batch Order Triage & Prioritized Operations Queue")
    st.write(
        f"Upload a CSV containing the **{len(FEATURE_COLS)} purchase-time feature columns** "
        "(or `order_purchase_timestamp` instead of `purchase_hour`/`purchase_dayofweek`/`purchase_month`), "
        "or load the bundled 50-order demo queue (`data/sample_orders_queue.csv`)."
    )

    b_col1, b_col2 = st.columns([1.45, 1.05])
    with b_col1:
        uploaded_csv = st.file_uploader("Upload Order-Time CSV", type=["csv"])
    with b_col2:
        use_sample = st.checkbox(
            "Use Bundled 50-Order Sample Queue (`data/sample_orders_queue.csv`)",
            value=(uploaded_csv is None),
        )
        if SAMPLE_CSV_PATH.exists():
            st.download_button(
                "📄 Download Sample CSV Template",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="sample_orders_template.csv",
                mime="text/csv",
            )

    batch_input_df = None
    if uploaded_csv is not None:
        try:
            batch_input_df = pd.read_csv(uploaded_csv)
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV file: {exc}")
    elif use_sample and SAMPLE_CSV_PATH.exists():
        batch_input_df = pd.read_csv(SAMPLE_CSV_PATH)

    if batch_input_df is not None:
        clean_batch, b_errs, b_warns = validate_and_prepare_orders(
            batch_input_df, FEATURE_COLS, NUM_COLS, CAT_COLS, VALID_CATEGORIES
        )
        if b_errs:
            st.error("Batch Input Validation Failed — please resolve the following issue(s):")
            for err in b_errs:
                st.markdown(f"- ❌ {err}")
        else:
            for w in b_warns:
                st.warning(w)

            probs = calibrated_model.predict_proba(clean_batch[FEATURE_COLS])[:, 1]
            scored = clean_batch.copy()
            if "order_id" not in scored.columns:
                scored.insert(0, "order_id", [f"ord_{i:04d}" for i in range(1, len(scored) + 1)])

            scored["carrier_buffer_days"] = (
                scored["estimated_delivery_days"] - scored["avg_shipping_limit_days"]
            ).round(1)
            scored["calibrated_late_risk_%"] = (probs * 100.0).round(2)
            scored["flag_for_followup"] = probs >= active_thresh
            scored["risk_tier"] = [
                classify_risk_tier(float(p), thr_f1, thr_watch)[0].split("—")[0].strip()
                for p in probs
            ]
            scored = scored.sort_values("calibrated_late_risk_%", ascending=False).reset_index(drop=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Orders Validated", f"{len(scored):,}")
            m2.metric(f"Flagged @ {active_thresh:.1%}", f"{int(scored['flag_for_followup'].sum()):,}")
            m3.metric("Queue Alert Share", f"{scored['flag_for_followup'].mean():.1%}")
            m4.metric("Highest Order Risk", f"{scored['calibrated_late_risk_%'].max():.1f}%")

            display_cols = [
                "order_id",
                "calibrated_late_risk_%",
                "risk_tier",
                "flag_for_followup",
                "seller_state",
                "customer_state",
                "purchase_month",
                "estimated_delivery_days",
                "avg_shipping_limit_days",
                "carrier_buffer_days",
                "product_category",
                "payment_type",
                "total_price",
                "total_freight",
            ]
            st.dataframe(scored[display_cols], width="stretch", hide_index=True)

            csv_bytes = scored.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Prioritized Operations Queue (CSV)",
                data=csv_bytes,
                file_name="prioritized_delivery_risk_queue.csv",
                mime="text/csv",
            )

            st.divider()
            st.markdown("#### Inspect Local SHAP Explanation for Any Queued Order")
            chosen_oid = st.selectbox("Select `order_id` from Queue", scored["order_id"].tolist(), index=0)
            sel_row = scored.loc[scored["order_id"] == chosen_oid, FEATURE_COLS].iloc[[0]]
            sp_prob, sp_drivers = compute_local_explanation(
                raw_pipeline, calibrated_model, shap_explainer, sel_row, CAT_COLS, top_k=8
            )
            fig_q = plot_local_shap_figure(sp_drivers, sp_prob, HISTORICAL_BASE_RATE)
            st.pyplot(fig_q, clear_figure=True)


# ==============================================================================
# TAB 3: GLOBAL XAI, MODEL COMPARISON, SCHEMA & LIMITATIONS
# ==============================================================================
with tab_insights:
    st.subheader("🧠 Global Model Behavior, Cross-Model Benchmarks & Scope Boundaries")
    g1, g2 = st.columns([1.15, 1.0])

    with g1:
        st.markdown("#### Top Global SHAP Drivers (`models/global_shap_importance.csv`)")
        if not global_shap_df.empty and {"Feature", "Mean |SHAP|"}.issubset(global_shap_df.columns):
            top_g = global_shap_df.head(12).iloc[::-1].copy()
            top_g["Label"] = top_g["Feature"].map(lambda f: HUMAN_LABELS.get(f, f))
            fig_g, ax_g = plt.subplots(figsize=(7.4, 4.4))
            ax_g.barh(top_g["Label"], top_g["Mean |SHAP|"], color="#2563eb", edgecolor="#1e293b")
            ax_g.set_xlabel("Mean |SHAP| Impact on Late-Delivery Prediction")
            ax_g.set_title(f"Global Feature Importance — Tuned {champion_name}", fontweight="bold")
            ax_g.grid(axis="x", alpha=0.3)
            fig_g.tight_layout()
            st.pyplot(fig_g, clear_figure=True)
        else:
            st.info("Global SHAP CSV not found. Run `python src/explain.py` to generate it.")

    with g2:
        st.markdown(f"#### Trained Pipeline Schema Verification (`{len(FEATURE_COLS)}` Required Inputs)")
        if schema_ok:
            st.success(schema_msg)
        else:
            st.error(schema_msg)

        schema_tbl = pd.DataFrame(
            {
                "Feature Column": FEATURE_COLS,
                "Type": ["Numeric" if c in NUM_COLS else "Categorical" for c in FEATURE_COLS],
                "Description": [HUMAN_LABELS.get(c, c) for c in FEATURE_COLS],
            }
        )
        st.dataframe(schema_tbl, width="stretch", hide_index=True, height=340)

    if not comparison_df.empty:
        st.divider()
        st.markdown("#### Cross-Model Validation Benchmarks (Baseline vs. Tuned)")
        st.dataframe(comparison_df, width="stretch", hide_index=True)

    st.divider()
    st.warning(
        "### ⚠️ Scope, Bias & Safety Boundaries\n"
        "1. **Decision-Support Prototype Only:** This dashboard prioritizes proactive human follow-up "
        "(early seller dispatch reminders, upgraded carrier tracking, or realistic checkout ETA buffers). "
        "It must **never** be used to auto-cancel customer orders, penalize sellers, or restrict service to remote states.\n"
        "2. **Purchase-Time Blind Spots:** Predictions rely strictly on checkout-time features. Post-checkout events "
        "(warehouse stockouts, carrier strikes, extreme weather, or recipient absence) are unobserved at purchase time.\n"
        "3. **Geographic Concentration & Historical Scope:** ~71% of training orders originate from São Paulo (`SP`) sellers "
        "(2016–2018 Olist data). Predictions on low-volume remote routes carry higher uncertainty and require periodic recalibration."
    )
