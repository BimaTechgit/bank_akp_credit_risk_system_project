"""Entry point aplikasi Bank AKP Credit Risk & Portfolio Intelligence System."""

import plotly.graph_objects as go
import streamlit as st

from utils import (
    COLORS,
    TIER_COLOR_MAP,
    TIER_ORDER,
    fmt_int,
    fmt_ntd_compact,
    inject_theme,
    load_core_artifacts,
    render_disclaimer,
    style_plotly,
)

st.set_page_config(
    page_title="Bank AKP — Credit Risk & Portfolio Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

try:
    data = load_core_artifacts()
except Exception as exc:
    st.error(f"Gagal memuat artefak dari folder `artifacts/`: {exc}")
    st.stop()

df = data["scored"]
audit = data["audit"]
metrics = data["metrics"]
champ = metrics["holdout_metrics"]["champion"]
base = metrics["holdout_metrics"]["baseline_logreg"]

st.markdown(
    """
    <div class="akp-hero">
        <h1>Bank AKP — Credit Risk & Portfolio Intelligence System</h1>
        <p>Prototipe analitik risiko kredit & early warning system berbasis probabilitas gagal bayar (PD) terkalibrasi,
        SHAP explainability, dan simulasi kebijakan portofolio — PoC pada 30.000 rekening UCI (Apr–Sep 2005).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- KPI Strip Portofolio ---
total_limit = float(df["LIMIT_BAL"].sum())
total_ead = float(df["ead_proxy_sep"].sum())
default_rate = float(df["DEFAULT_NEXT_MONTH"].mean() * 100)
total_el = float(df["el_proxy_lgd45"].sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Nasabah", fmt_int(len(df)))
c2.metric("Total Limit Kredit", fmt_ntd_compact(total_limit))
c3.metric("EAD Proxy (Sep 2005)", fmt_ntd_compact(total_ead), f"{total_ead / total_limit * 100:.1f}% dari limit")
c4.metric("Default Rate Aktual", f"{default_rate:.2f}%", f"{fmt_int(df['DEFAULT_NEXT_MONTH'].sum())} akun")
c5.metric(
    "Holdout ROC-AUC / KS",
    f"{champ['roc_auc']:.4f} / {champ['ks_stat']:.4f}",
    f"+{(champ['roc_auc'] - base['roc_auc']):.4f} AUC vs LogReg",
)

# --- Ringkasan Visual Eksekutif ---
left, right = st.columns([1.15, 1.0])

with left:
    tier_grp = (
        df.groupby("risk_tier", as_index=False)
        .agg(nasabah=("ID", "size"), el_sum=("el_proxy_lgd45", "sum"), avg_pd=("pd_score", "mean"))
    )
    tier_grp["risk_tier"] = tier_grp["risk_tier"].astype(str)
    tier_grp["order"] = tier_grp["risk_tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    tier_grp = tier_grp.sort_values("order")
    tier_grp["cust_pct"] = tier_grp["nasabah"] / len(df) * 100
    tier_grp["el_pct"] = tier_grp["el_sum"] / total_el * 100

    fig = go.Figure()
    fig.add_bar(
        x=tier_grp["risk_tier"],
        y=tier_grp["cust_pct"],
        name="Porsi Nasabah (%)",
        marker_color=COLORS["navy"],
        text=[f"{v:.1f}%" for v in tier_grp["cust_pct"]],
        textposition="outside",
    )
    fig.add_bar(
        x=tier_grp["risk_tier"],
        y=tier_grp["el_pct"],
        name="Porsi EL Proxy (%)",
        marker_color=[TIER_COLOR_MAP[t] for t in tier_grp["risk_tier"]],
        text=[f"{v:.1f}%" for v in tier_grp["el_pct"]],
        textposition="outside",
    )
    fig.update_layout(barmode="group", yaxis_title="Persentase (%)")
    style_plotly(fig, height=340, title="Konsentrasi Risiko: Porsi Nasabah vs Expected Loss (LGD 45%)")
    st.plotly_chart(fig, use_container_width=True)

with right:
    comp_labels = ["ROC-AUC", "Gini", "PR-AUC", "KS Stat", "Brier (↓ lebih baik)"]
    comp_base = [base["roc_auc"], base["gini"], base["pr_auc"], base["ks_stat"], base["brier_score"]]
    comp_champ = [champ["roc_auc"], champ["gini"], champ["pr_auc"], champ["ks_stat"], champ["brier_score"]]

    fig_m = go.Figure()
    fig_m.add_bar(
        x=comp_labels,
        y=comp_base,
        name="Baseline LogReg",
        marker_color="#94A3B8",
        text=[f"{v:.4f}" for v in comp_base],
        textposition="outside",
    )
    fig_m.add_bar(
        x=comp_labels,
        y=comp_champ,
        name=f"Champion {metrics['champion_model']['family']} ({metrics['champion_model']['calibration_method']})",
        marker_color=COLORS["teal"],
        text=[f"{v:.4f}" for v in comp_champ],
        textposition="outside",
    )
    fig_m.update_layout(barmode="group", yaxis_title="Nilai Metrik")
    style_plotly(fig_m, height=340, title="Performa Holdout Test (n = 6.000): Baseline vs Champion")
    st.plotly_chart(fig_m, use_container_width=True)

# --- Navigasi Cepat Multi-Halaman ---
st.subheader("Navigasi Modul Dashboard")
n1, n2, n3, n4 = st.columns(4)
with n1:
    st.markdown("**1. Portfolio Health Overview**")
    st.caption("KPI terfilter, tren 6 bulan (Apr–Sep 2005), HHI, dan jawaban 6 Business Questions EDA.")
    st.page_link("pages/1_Portfolio_Health_Overview.py", label="Buka Modul →", icon="📊")
with n2:
    st.markdown("**2. Risk Segmentation & Roll Rate**")
    st.caption("Matriks transisi Roll Rate, arah membaik/memburuk, utilisasi vs PD, dan ekspor CSV segmen.")
    st.page_link("pages/2_Risk_Segmentation_and_Roll_Rate.py", label="Buka Modul →", icon="🔄")
with n3:
    st.markdown("**3. Individual Scoring & SHAP**")
    st.caption("Inspeksi skor PD & kontribusi SHAP per nasabah serta simulasi profil baru (What-If).")
    st.page_link("pages/3_Individual_Scoring_and_Explainability.py", label="Buka Modul →", icon="🔍")
with n4:
    st.markdown("**4. Policy Simulator & Surveillance**")
    st.caption("Slider cutoff PD, Confusion Matrix & F1/Recall/Precision live, before/after EL, ROC/KS/PSI.")
    st.page_link("pages/4_Policy_Simulator_and_Surveillance.py", label="Buka Modul →", icon="🎛️")

with st.expander("Ringkasan Kualitas Data & Spesifikasi Model (Audit M1–M4)"):
    raw_audit = audit["raw_audit"]
    clean_sum = audit["cleaning_summary"]
    st.markdown(
        f"""
        - **Dataset**: `{raw_audit['source_file']}` — **{fmt_int(raw_audit['rows'])}** baris, **{raw_audit['cols']}** kolom, **{raw_audit['missing_total']}** missing value, **{raw_audit['duplicate_ids']}** duplikat ID.
        - **Penanganan Anomali**: `{clean_sum['edu_remapped_rows']}` baris `EDUCATION` (`0, 5, 6`) & `{clean_sum['mar_remapped_rows']}` baris `MARRIAGE` (`0`) dipetakan ke `Others/Unknown`; `{fmt_int(raw_audit['neg_bill_cells'])}` sel tagihan negatif (`{fmt_int(raw_audit['neg_bill_customers'])}` nasabah) dipertahankan sebagai saldo kredit/*overpayment*.
        - **Model Terpilih**: `{metrics['champion_model']['family']}` + kalibrasi `{metrics['champion_model']['calibration_method']}` dengan **{metrics['champion_model']['feature_count']} fitur** (23 mentah + 27 perilaku 6 bulan), dilatih tanpa `scale_pos_weight` agar rata-rata PD (`{champ['avg_pred_pd']:.2%}`) selaras dengan kejadian nyata (`{champ['observed_default_rate']:.2%}`).
        - **Stabilitas PSI (PD Score)**: `{metrics['psi_summary']['pd_score_psi']:.5f}` — *{metrics['psi_summary']['status']}*.
        - **Sitasi**: {audit['citation']}
        """
    )

render_disclaimer()
