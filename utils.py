"""Utilitas bersama untuk dashboard Bank AKP Credit Risk & Portfolio Intelligence System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

COLORS = {
    "navy": "#0F2942",
    "slate_blue": "#1E4976",
    "teal": "#0D9488",
    "low": "#10B981",
    "medium": "#3B82F6",
    "high": "#F59E0B",
    "critical": "#DC2626",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg_soft": "#F8FAFC",
}

TIER_ORDER = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
TIER_COLOR_MAP = {
    "Low Risk": COLORS["low"],
    "Medium Risk": COLORS["medium"],
    "High Risk": COLORS["high"],
    "Critical Risk": COLORS["critical"],
}

PAY_ORDER = ["No Consumption", "Paid in Full", "Revolving (Current)", "DPD 1M", "DPD 2M", "DPD 3M+"]
LIMIT_ORDER = ["<=50K", "50K-100K", "100K-200K", "200K-350K", ">350K"]
UTIL_ORDER = ["0% (No Bill)", "1%-30%", "31%-60%", "61%-80%", "81%-100%", ">100% (Over-limit)"]
AGE_ORDER = ["18-25", "26-35", "36-45", "46-55", ">55"]
BEHAVIOR_ORDER = ["Revolver", "Transactor", "Inactive / Low Use", "Delinquent History"]

MONTH_SPECS = [
    ("Apr 2005", "PAY_6", "BILL_AMT6", "PAY_AMT6"),
    ("May 2005", "PAY_5", "BILL_AMT5", "PAY_AMT5"),
    ("Jun 2005", "PAY_4", "BILL_AMT4", "PAY_AMT4"),
    ("Jul 2005", "PAY_3", "BILL_AMT3", "PAY_AMT3"),
    ("Aug 2005", "PAY_2", "BILL_AMT2", "PAY_AMT2"),
    ("Sep 2005", "PAY_0", "BILL_AMT1", "PAY_AMT1"),
]

PAY_STATUS_LABEL = {
    -2: "No Consumption",
    -1: "Paid in Full",
    0: "Revolving (Current)",
    1: "DPD 1M",
    2: "DPD 2M",
    3: "DPD 3M+",
}


def inject_theme() -> None:
    """Injeksi CSS ringan untuk tampilan kartu KPI korporat yang rapi."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F2942;
            border-radius: 8px;
            padding: 12px 14px;
        }
        div[data-testid="stMetric"] label {
            color: #475569;
            font-size: 0.80rem;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #0F2942;
            font-size: 1.45rem;
            font-weight: 700;
        }
        .akp-hero {
            background: linear-gradient(120deg, #0F2942 0%, #1E4976 65%, #0D9488 100%);
            color: #FFFFFF;
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .akp-hero h1 { color: #FFFFFF; margin: 0 0 0.25rem 0; font-size: 1.65rem; }
        .akp-hero p { color: #E2E8F0; margin: 0; font-size: 0.92rem; }
        .akp-callout {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0D9488;
            border-radius: 6px;
            padding: 0.75rem 1rem;
            font-size: 0.88rem;
            color: #1E2942;
        }
        .akp-disclaimer {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 6px;
            padding: 0.65rem 0.9rem;
            font-size: 0.80rem;
            color: #78350F;
            margin-top: 1.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    """Standarisasi gaya grafik Plotly agar konsisten di seluruh halaman."""
    layout_kwargs: dict[str, Any] = dict(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=24, t=54 if title else 34, b=40),
        font=dict(family="sans-serif", size=12, color="#0F172A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title_text=""),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#0F2942", font_color="#FFFFFF"),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, x=0.01, font=dict(size=14, color="#0F2942"))
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor="#CBD5E1")
    return fig


def fmt_ntd_compact(val: float) -> str:
    """Format nominal NT$ ringkas untuk kartu KPI berbahasa Indonesia."""
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1e9:
        return f"{sign}NT$ {abs_val / 1e9:.2f} M"
    if abs_val >= 1e6:
        return f"{sign}NT$ {abs_val / 1e6:.2f} jt"
    if abs_val >= 1e3:
        return f"{sign}NT$ {abs_val / 1e3:.1f} rb"
    return f"{sign}NT$ {abs_val:,.0f}"


def fmt_int(val: float | int) -> str:
    return f"{int(round(val)):,}"


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Ekspor DataFrame ke bytes CSV UTF-8-SIG (ramah Microsoft Excel)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def resolve_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    """Temukan nama kolom pertama yang cocok (case-sensitive lalu case-insensitive)."""
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {c.lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    if required:
        raise KeyError(f"Kolom tidak ditemukan dari kandidat {candidates}. Tersedia: {list(df.columns)}")
    return None


@st.cache_data(show_spinner=False)
def load_json(filename: str) -> dict[str, Any]:
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Artefak tidak ditemukan: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_optional_json(filename: str) -> dict[str, Any] | None:
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_parquet(filename: str) -> pd.DataFrame:
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Artefak tidak ditemukan: {path}")
    return pd.read_parquet(path)


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> tuple[Any | None, str | None]:
    path = ARTIFACTS_DIR / "model_pipeline.joblib"
    if not path.exists():
        return None, f"File model tidak ditemukan di {path}."
    try:
        return joblib.load(path), None
    except Exception as exc:  # pragma: no cover - proteksi beda versi library di cloud
        return None, f"Gagal memuat model_pipeline.joblib ({type(exc).__name__}: {exc})."


def extract_predictor(bundle: Any) -> Any | None:
    """Ambil objek estimator yang memiliki method predict_proba dari bundle joblib."""
    if bundle is None:
        return None
    if hasattr(bundle, "predict_proba") and callable(bundle.predict_proba):
        return bundle
    if isinstance(bundle, dict):
        priority_keys = [
            "calibrated_pipeline",  
            "champion_pipeline",
            "pipeline",
            "champion_model",
            "calibrated_model",
            "model",
            "estimator",
            "champion",
        ]


        for key in priority_keys:
            obj = bundle.get(key)
            if obj is not None and hasattr(obj, "predict_proba") and callable(obj.predict_proba):
                return obj
        for obj in bundle.values():
            if hasattr(obj, "predict_proba") and callable(obj.predict_proba):
                return obj
    return None


@st.cache_data(show_spinner=False)
def load_core_artifacts() -> dict[str, Any]:
    """Muat paket artefak utama sekali saja dengan cache Streamlit."""
    return {
        "scored": load_parquet("scored_portfolio.parquet"),
        "roll_rate": load_parquet("roll_rate.parquet"),
        "hhi": load_parquet("hhi_concentration.parquet"),
        "shap_local": load_parquet("shap_data.parquet"),
        "audit": load_json("audit_summary.json"),
        "eda": load_json("eda_features_summary.json"),
        "metrics": load_json("metrics_summary.json"),
        "bridge": load_optional_json("bridge_summary.json"),
    }


def get_action_map(metrics_meta: dict[str, Any]) -> dict[str, str]:
    return {item["tier"]: item["action"] for item in metrics_meta.get("risk_tier_config", [])}


def assign_risk_tier(pd_value: float, metrics_meta: dict[str, Any]) -> str:
    for item in sorted(metrics_meta.get("risk_tier_config", []), key=lambda x: x["order"]):
        if item["pd_min"] <= pd_value < item["pd_max"]:
            return item["tier"]
    return "Critical Risk" if pd_value >= 0.45 else "Low Risk"


def sort_categorical_frame(df: pd.DataFrame, col: str) -> pd.DataFrame:
    order_lookup = {
        "risk_tier": TIER_ORDER,
        "PAY_BUCKET_SEP": PAY_ORDER,
        "LIMIT_BAND": LIMIT_ORDER,
        "UTIL_BAND": UTIL_ORDER,
        "AGE_BAND": AGE_ORDER,
        "BEHAVIOR_SEGMENT": BEHAVIOR_ORDER,
    }
    if col in order_lookup:
        present = [v for v in order_lookup[col] if v in set(df[col].astype(str))]
        extras = [v for v in df[col].astype(str).unique() if v not in present]
        out = df.copy()
        out[col] = pd.Categorical(out[col].astype(str), categories=present + extras, ordered=True)
        return out.sort_values(col).reset_index(drop=True)
    return df.sort_values("default_rate_pct", ascending=False).reset_index(drop=True)


def render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render filter sidebar terpadu untuk halaman analitik portofolio."""
    st.sidebar.markdown("### Filter Portofolio")

    def _reset_filters() -> None:
        st.session_state["flt_split"] = "Semua (30.000)"
        st.session_state["flt_tiers"] = TIER_ORDER.copy()
        st.session_state["flt_behavior"] = sorted(df["BEHAVIOR_SEGMENT"].dropna().unique().tolist())
        st.session_state["flt_limit"] = [v for v in LIMIT_ORDER if v in set(df["LIMIT_BAND"].unique())]
        st.session_state["flt_edu"] = sorted(df["EDUCATION_LABEL"].dropna().unique().tolist())

    st.session_state.setdefault("flt_split", "Semua (30.000)")
    st.session_state.setdefault("flt_tiers", TIER_ORDER.copy())
    all_behaviors = sorted(df["BEHAVIOR_SEGMENT"].dropna().unique().tolist())
    all_limits = [v for v in LIMIT_ORDER if v in set(df["LIMIT_BAND"].unique())]
    all_edu = sorted(df["EDUCATION_LABEL"].dropna().unique().tolist())
    st.session_state.setdefault("flt_behavior", all_behaviors)
    st.session_state.setdefault("flt_limit", all_limits)
    st.session_state.setdefault("flt_edu", all_edu)

    split_choice = st.sidebar.radio(
        "Cakupan Sampel",
        ["Semua (30.000)", "Holdout Test (6.000)", "Train OOF (24.000)"],
        key="flt_split",
    )
    tiers = st.sidebar.multiselect("Risk Tier", TIER_ORDER, key="flt_tiers")
    behaviors = st.sidebar.multiselect("Segmen Perilaku 6 Bln", all_behaviors, key="flt_behavior")
    limits = st.sidebar.multiselect("Kelompok Limit (NT$)", all_limits, key="flt_limit")
    edus = st.sidebar.multiselect("Pendidikan", all_edu, key="flt_edu")

    st.sidebar.button("Reset Filter", on_click=_reset_filters, use_container_width=True)

    mask = pd.Series(True, index=df.index)
    if split_choice.startswith("Holdout"):
        mask &= df["data_split"] == "test"
    elif split_choice.startswith("Train"):
        mask &= df["data_split"] == "train"
    if tiers:
        mask &= df["risk_tier"].isin(tiers)
    if behaviors:
        mask &= df["BEHAVIOR_SEGMENT"].isin(behaviors)
    if limits:
        mask &= df["LIMIT_BAND"].isin(limits)
    if edus:
        mask &= df["EDUCATION_LABEL"].isin(edus)

    filtered = df.loc[mask].copy()
    st.sidebar.caption(f"Menampilkan **{len(filtered):,}** dari **{len(df):,}** nasabah ({len(filtered) / len(df) * 100:.1f}%).")
    return filtered


def build_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Hitung tren portofolio 6 bulan (Apr–Sep 2005) langsung dari DataFrame terfilter."""
    total_limit = float(df["LIMIT_BAL"].sum())
    n = len(df)
    rows = []
    for month_label, pay_col, bill_col, pay_amt_col in MONTH_SPECS:
        pay_s = df[pay_col]
        bill_s = df[bill_col]
        pay_amt_s = df[pay_amt_col]
        pos_bill_sum = float(np.maximum(bill_s.to_numpy(dtype=float), 0.0).sum())
        rows.append(
            {
                "month": month_label,
                "delayed_1m_plus_pct": float((pay_s >= 1).mean() * 100) if n else 0.0,
                "severe_2m_plus_pct": float((pay_s >= 2).mean() * 100) if n else 0.0,
                "revolving_pct": float((pay_s == 0).mean() * 100) if n else 0.0,
                "avg_bill": float(bill_s.mean()) if n else 0.0,
                "avg_pay": float(pay_amt_s.mean()) if n else 0.0,
                "util_portfolio_pct": (pos_bill_sum / total_limit * 100) if total_limit > 0 else 0.0,
                "total_pos_bill": pos_bill_sum,
            }
        )
    return pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    cutoff: float,
    el_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Hitung metrik evaluasi klasik (Confusion Matrix, Acc, Precision, Recall, F1) di satu cutoff."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    preds = (p >= cutoff).astype(int)

    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    total = max(len(y), 1)

    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    el_captured_pct = 0.0
    if el_values is not None:
        el_arr = np.asarray(el_values, dtype=float)
        total_el = float(el_arr.sum())
        if total_el > 0:
            el_captured_pct = float(el_arr[preds == 1].sum() / total_el * 100)

    return {
        "cutoff": float(cutoff),
        "flagged": int(tp + fp),
        "flagged_pct": float((tp + fp) / total * 100),
        "accuracy_pct": acc * 100,
        "precision_pct": prec * 100,
        "recall_pct": rec * 100,
        "f1_pct": f1 * 100,
        "fpr": fpr,
        "tpr": rec,
        "el_captured_pct": el_captured_pct,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


def compute_cutoff_sweep(y_true: np.ndarray, probs: np.ndarray, step: float = 0.01) -> pd.DataFrame:
    """Bangun kurva Accuracy, Precision, Recall, dan F1 terhadap seluruh rentang cutoff PD."""
    cutoffs = np.round(np.arange(0.05, 0.801, step), 4)
    rows = [compute_classification_metrics(y_true, probs, float(c)) for c in cutoffs]
    return pd.DataFrame(rows)


def compute_behavior_features(
    raw_inputs: dict[str, float | int],
    model_feature_cols: list[str],
) -> pd.DataFrame:
    """Hitung ulang 27 fitur perilaku dari input 6 bulan menjadi tepat 50 fitur model."""
    limit_bal = float(raw_inputs["LIMIT_BAL"])
    denom_limit = max(limit_bal, 1.0)

    bills = np.array([float(raw_inputs[f"BILL_AMT{i}"]) for i in range(1, 7)], dtype=float)
    pays = np.array([float(raw_inputs[f"PAY_AMT{i}"]) for i in range(1, 7)], dtype=float)
    pay_statuses = [int(raw_inputs[f"PAY_{c}"]) for c in (0, 2, 3, 4, 5, 6)]

    # Rasio utilisasi 6 bulan (di-clip [0, 2.0])
    utils = np.clip(np.maximum(bills, 0.0) / denom_limit, 0.0, 2.0)
    util_latest = float(utils[0])
    util_mean_6m = float(np.mean(utils))
    util_max_6m = float(np.max(utils))
    util_std_6m = float(np.std(utils, ddof=0))
    util_trend_recent = float(utils[0] - np.mean(utils[1:]))
    over_limit_months_6m = int(np.sum(bills > limit_bal))
    has_neg_bill_6m = int(np.any(bills < 0))

    # Payment ratio: selaraskan PAY_AMT[t] dengan BILL_AMT[t+1] (t=1..5)
    due_pr_list = []
    zero_pay_with_bill = 0
    no_due_bill = 0
    pr_latest = 1.0
    for idx in range(5):
        prev_bill = bills[idx + 1]
        curr_pay = pays[idx]
        if prev_bill <= 0:
            no_due_bill += 1
            if idx == 0:
                pr_latest = 1.0
        else:
            ratio = float(np.clip(curr_pay / prev_bill, 0.0, 2.0))
            due_pr_list.append(ratio)
            if idx == 0:
                pr_latest = ratio
            if curr_pay == 0:
                zero_pay_with_bill += 1
    pay_ratio_mean_5m = float(np.mean(due_pr_list)) if due_pr_list else 1.0

    prev_bills_pos_sum = float(np.maximum(bills[1:6], 0.0).sum())
    total_pay_to_bill_5m = 1.0 if prev_bills_pos_sum <= 0 else float(np.clip(pays[:5].sum() / prev_bills_pos_sum, 0.0, 2.0))
    pay_to_limit_mean_6m = float(np.clip(pays.mean() / denom_limit, 0.0, 2.0))

    # Statistik keterlambatan 6 bulan (nilai positif PAY_*)
    delinq = np.array([max(p, 0) for p in pay_statuses], dtype=float)
    delinq_latest = int(delinq[0])
    delinq_count_6m = int(np.sum(delinq >= 1))
    severe_delinq_count_6m = int(np.sum(delinq >= 2))
    delinq_max_6m = int(np.max(delinq))
    delinq_ever_6m = int(delinq_count_6m > 0)

    streak = 0
    for val in delinq:
        if val >= 1:
            streak += 1
        else:
            break

    delinq_momentum_recent = float(delinq[0] - np.mean(delinq[1:]))
    delinq_slope_6m = float(np.polyfit(np.arange(6, dtype=float), delinq[::-1], 1)[0])

    revolving_months_6m = int(sum(p == 0 for p in pay_statuses))
    paid_in_full_months_6m = int(sum(p == -1 for p in pay_statuses))
    inactive_months_6m = int(sum(p == -2 for p in pay_statuses))
    bill_mean_6m = float(np.mean(bills))
    bill_growth_to_limit = float(np.clip((bills[0] - bills[5]) / denom_limit, -2.0, 2.0))

    row: dict[str, float | int] = dict(raw_inputs)
    row.update(
        {
            "util_latest": util_latest,
            "util_mean_6m": util_mean_6m,
            "util_max_6m": util_max_6m,
            "util_std_6m": util_std_6m,
            "util_trend_recent": util_trend_recent,
            "over_limit_months_6m": over_limit_months_6m,
            "has_neg_bill_6m": has_neg_bill_6m,
            "pay_ratio_latest": pr_latest[0],
            "pay_ratio_mean_5m": float(np.mean(pr_latest)),
            "total_pay_to_bill_5m": total_pay_to_bill_5m,
            "pay_to_limit_mean_6m": pay_to_limit_mean_6m,
            "zero_pay_with_bill_5m": zero_pay_with_bill,
            "no_due_bill_months_5m": no_due_bill,
            "pay_amt_mean_6m": float(np.mean(pays)),
            "delinq_latest": delinq_latest,
            "delinq_count_6m": delinq_count_6m,
            "severe_delinq_count_6m": severe_delinq_count_6m,
            "delinq_max_6m": delinq_max_6m,
            "delinq_ever_6m": delinq_ever_6m,
            "delinq_streak_latest": streak,
            "delinq_momentum_recent": delinq_momentum_recent,
            "delinq_slope_6m": delinq_slope_6m,
            "revolving_months_6m": revolving_months_6m,
            "paid_in_full_months_6m": paid_in_full_months_6m,
            "inactive_months_6m": inactive_months_6m,
            "bill_mean_6m": bill_mean_6m,
            "bill_growth_to_limit": bill_growth_to_limit,
        }
    )
    return pd.DataFrame([{col: row[col] for col in model_feature_cols}])


def render_disclaimer() -> None:
    """Footer transparansi metodologi & asumsi yang muncul konsisten di setiap halaman."""
    st.markdown(
        """
        <div class="akp-disclaimer">
            <strong>Disclaimer PoC Bank AKP:</strong> Dataset publik <em>UCI Default of Credit Card Clients</em>
            (Apr–Sep 2005, n = 30.000; Yeh, 2009 — CC BY 4.0) digunakan sebagai <em>Proof of Concept</em>.
            Nilai <code>ead_proxy_sep = max(BILL_AMT1, 0)</code> dan asumsi <code>LGD = 45%</code> bersifat
            <strong>ilustratif</strong> karena data pemulihan (<em>recovery</em>) dan <em>charge-off</em> aktual tidak
            tersedia. Stabilitas PSI dihitung pada split <em>train OOF vs stratified holdout</em>, bukan drift
            <em>out-of-time (OOT)</em> produksi.
        </div>
        """,
        unsafe_allow_html=True,
    )
