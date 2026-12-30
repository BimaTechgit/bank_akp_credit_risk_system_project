"""Halaman 1: Portfolio Health Overview, tren 6 bulan, HHI, dan Business Questions EDA."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils import (
    COLORS,
    TIER_COLOR_MAP,
    TIER_ORDER,
    build_monthly_summary,
    df_to_csv_bytes,
    fmt_int,
    fmt_ntd_compact,
    get_action_map,
    inject_theme,
    load_core_artifacts,
    render_disclaimer,
    render_sidebar_filters,
    style_plotly,
)

st.set_page_config(page_title="Portfolio Health Overview | Bank AKP", page_icon="📊", layout="wide")
inject_theme()

data = load_core_artifacts()
df_all = data["scored"]
hhi_df = data["hhi"]
eda_meta = data["eda"]
metrics_meta = data["metrics"]
bridge = data["bridge"]

df = render_sidebar_filters(df_all)

st.title("Portfolio Health Overview")
st.caption("Gambaran kesehatan portofolio, dinamika 6 bulan (Apr–Sep 2005), konsentrasi eksposur (HHI), dan jawaban EDA.")

if df.empty:
    st.warning("Tidak ada nasabah yang cocok dengan kombinasi filter sidebar. Klik **Reset Filter**.")
    st.stop()

# --- KPI Cards (dengan pembanding terhadap keseluruhan portofolio) ---
base_dr = float(df_all["DEFAULT_NEXT_MONTH"].mean() * 100)
f_limit = float(df["LIMIT_BAL"].sum())
f_ead = float(df["ead_proxy_sep"].sum())
f_util = (f_ead / f_limit * 100) if f_limit > 0 else 0.0
f_dr = float(df["DEFAULT_NEXT_MONTH"].mean() * 100)
f_pd = float(df["pd_score"].mean() * 100)
f_el = float(df["el_proxy_lgd45"].sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Nasabah Terfilter", fmt_int(len(df)), f"{len(df) / len(df_all) * 100:.1f}% portofolio")
k2.metric("Total Limit Kredit", fmt_ntd_compact(f_limit))
k3.metric("EAD Proxy / Utilisasi", fmt_ntd_compact(f_ead), f"{f_util:.1f}% dari limit")
k4.metric("Default Rate / Avg PD", f"{f_dr:.2f}%", f"PD {f_pd:.2f}% ({f_dr - base_dr:+.2f} pp vs total)")
k5.metric("EL Proxy (LGD 45%)", fmt_ntd_compact(f_el), f"{f_el / df_all['el_proxy_lgd45'].sum() * 100:.1f}% total EL")

# --- Row 1: Tren 6 Bulan (Apr–Sep 2005) ---
monthly = build_monthly_summary(df)
col_t1, col_t2 = st.columns(2)

with col_t1:
    fig_dpd = go.Figure()
    fig_dpd.add_scatter(
        x=monthly["month"],
        y=monthly["delayed_1m_plus_pct"],
        mode="lines+markers+text",
        name="DPD 1M+ (%)",
        line=dict(color=COLORS["high"], width=3),
        text=[f"{v:.1f}%" for v in monthly["delayed_1m_plus_pct"]],
        textposition="top center",
    )
    fig_dpd.add_scatter(
        x=monthly["month"],
        y=monthly["severe_2m_plus_pct"],
        mode="lines+markers",
        name="DPD 2M+ (%)",
        line=dict(color=COLORS["critical"], width=2.5, dash="dot"),
    )
    fig_dpd.update_layout(yaxis_title="Porsi Rekening (%)")
    style_plotly(fig_dpd, height=340, title="Tren Rekening Menunggak Bulanan (Apr–Sep 2005)")
    st.plotly_chart(fig_dpd, use_container_width=True)

with col_t2:
    fig_bp = make_subplots(specs=[[{"secondary_y": True}]])
    fig_bp.add_bar(
        x=monthly["month"],
        y=monthly["avg_bill"],
        name="Rata-rata Tagihan (NT$)",
        marker_color=COLORS["navy"],
        opacity=0.88,
        secondary_y=False,
    )
    fig_bp.add_bar(
        x=monthly["month"],
        y=monthly["avg_pay"],
        name="Rata-rata Pembayaran (NT$)",
        marker_color=COLORS["teal"],
        opacity=0.90,
        secondary_y=False,
    )
    fig_bp.add_scatter(
        x=monthly["month"],
        y=monthly["util_portfolio_pct"],
        name="Utilisasi Portofolio (%)",
        mode="lines+markers",
        line=dict(color=COLORS["critical"], width=2.5),
        secondary_y=True,
    )
    fig_bp.update_layout(barmode="group")
    style_plotly(fig_bp, height=340, title="Rata-rata Tagihan vs Pembayaran & Utilisasi (%)")
    fig_bp.update_yaxes(title_text="Nominal (NT$)", secondary_y=False)
    fig_bp.update_yaxes(title_text="Utilisasi (%)", secondary_y=True, showgrid=False)
    st.plotly_chart(fig_bp, use_container_width=True)

# --- Row 2: Risk Tier Breakdown & HHI Concentration ---
col_r1, col_r2 = st.columns([1.1, 1.0])

with col_r1:
    action_map = get_action_map(metrics_meta)
    tier_tbl = (
        df.groupby("risk_tier", as_index=False)
        .agg(
            nasabah=("ID", "size"),
            ead_proxy=("ead_proxy_sep", "sum"),
            avg_pd_pct=("pd_score", lambda s: s.mean() * 100),
            observed_dr_pct=("DEFAULT_NEXT_MONTH", lambda s: s.mean() * 100),
            el_proxy=("el_proxy_lgd45", "sum"),
        )
    )
    tier_tbl["order"] = tier_tbl["risk_tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    tier_tbl = tier_tbl.sort_values("order").drop(columns="order")
    tier_tbl["porsi_nasabah_pct"] = tier_tbl["nasabah"] / len(df) * 100
    tier_tbl["porsi_ead_pct"] = (tier_tbl["ead_proxy"] / f_ead * 100) if f_ead > 0 else 0.0
    tier_tbl["porsi_el_pct"] = (tier_tbl["el_proxy"] / f_el * 100) if f_el > 0 else 0.0
    tier_tbl["aksi_operasional"] = tier_tbl["risk_tier"].map(action_map)

    fig_tier = go.Figure()
    for metric_col, label, color in [
        ("porsi_nasabah_pct", "Porsi Nasabah", COLORS["navy"]),
        ("porsi_ead_pct", "Porsi EAD Proxy", COLORS["teal"]),
        ("porsi_el_pct", "Porsi EL Proxy", COLORS["critical"]),
    ]:
        fig_tier.add_bar(
            x=tier_tbl["risk_tier"],
            y=tier_tbl[metric_col],
            name=label,
            marker_color=color,
            text=[f"{v:.1f}%" for v in tier_tbl[metric_col]],
            textposition="outside",
        )
    fig_tier.update_layout(barmode="group", yaxis_title="Persentase (%)")
    style_plotly(fig_tier, height=340, title="Distribusi Risk Tier: Nasabah vs EAD vs EL Proxy")
    st.plotly_chart(fig_tier, use_container_width=True)

with col_r2:
    exp_options = hhi_df["exposure_metric"].unique().tolist()
    selected_exp = st.radio(
        "Basis Metrik Eksposur HHI (Seluruh Portofolio)",
        exp_options,
        horizontal=True,
        format_func=lambda x: "EAD Proxy (Tagihan Sep)" if x == "ead_proxy_sep" else "Total Limit Kredit (LIMIT_BAL)",
    )
    hhi_sub = hhi_df.loc[hhi_df["exposure_metric"] == selected_exp].sort_values("hhi_score", ascending=True)

    fig_hhi = go.Figure()
    fig_hhi.add_bar(
        y=hhi_sub["dimension"],
        x=hhi_sub["hhi_score"],
        orientation="h",
        marker_color=[
            COLORS["critical"] if v >= 2500 else (COLORS["high"] if v >= 1500 else COLORS["low"])
            for v in hhi_sub["hhi_score"]
        ],
        text=[f"{v:,.0f} (norm {n:.2f})" for v, n in zip(hhi_sub["hhi_score"], hhi_sub["hhi_normalized"])],
        textposition="outside",
        customdata=hhi_sub[["top_segment", "top_segment_share_pct", "top_segment_default_rate_pct", "effective_n"]],
        hovertemplate=(
            "<b>%{y}</b><br>HHI: %{x:,.1f}<br>Segmen Teratas: %{customdata[0]} "
            "(%{customdata[1]:.2f}% eksposur, DR %{customdata[2]:.2f}%)<br>"
            "Effective N: %{customdata[3]:.2f}<extra></extra>"
        ),
    )
    fig_hhi.add_vline(x=1500, line_dash="dash", line_color=COLORS["high"], annotation_text="1.500 (Moderat)")
    fig_hhi.add_vline(x=2500, line_dash="dash", line_color=COLORS["critical"], annotation_text="2.500 (Tinggi)")
    fig_hhi.update_layout(xaxis_title="Skor HHI (0–10.000)", xaxis_range=[0, max(hhi_sub["hhi_score"].max() * 1.28, 3000)])
    style_plotly(fig_hhi, height=300, title="Indeks Konsentrasi Eksposur (HHI) per Dimensi")
    st.plotly_chart(fig_hhi, use_container_width=True)

st.markdown("#### Matriks Risk Tier & Rekomendasi Aksi Operasional (Score-to-Action)")
st.dataframe(
    tier_tbl.style.format(
        {
            "nasabah": "{:,.0f}",
            "ead_proxy": "NT$ {:,.0f}",
            "el_proxy": "NT$ {:,.0f}",
            "avg_pd_pct": "{:.2f}%",
            "observed_dr_pct": "{:.2f}%",
            "porsi_nasabah_pct": "{:.2f}%",
            "porsi_ead_pct": "{:.2f}%",
            "porsi_el_pct": "{:.2f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
st.download_button(
    "Unduh Ringkasan Risk Tier (CSV)",
    data=df_to_csv_bytes(tier_tbl),
    file_name="bank_akp_risk_tier_summary.csv",
    mime="text/csv",
)

# --- Bagian Jembatan Business Questions EDA (Gaya Data Analyst) ---
with st.expander("Ringkasan 6 Business Questions EDA & Top Korelasi Fitur (Gaya Data Analyst)"):
    eda_b = eda_meta["eda_baseline"]
    st.markdown(
        f"""
        - **BQ1 — Ukuran & Baseline Risiko:** {fmt_int(eda_b['customers'])} nasabah, total limit {fmt_ntd_compact(eda_b['total_limit_bal'])}, EAD proxy {fmt_ntd_compact(eda_b['total_ead_proxy_sep'])}, default rate rata-rata **{eda_b['default_rate']:.2%}**.
        - **BQ2 — Status Bayar Terakhir (`PAY_0`):** Keterlambatan melonjak tajam dari `Revolving (Current)` (**12,81%**) ke `DPD 1M` (**33,95%**), `DPD 2M` (**69,14%**), dan `DPD 3M+` (**71,92%**).
        - **BQ3 — Perilaku 6 Bulan (`BEHAVIOR_SEGMENT`):** `Delinquent History` (pernah telat dalam 6 bln) mencatat default rate **42,73%**, jauh melampaui `Revolver` disiplin (**10,65%**) yang justru menyumbang **68,28%** eksposur portofolio.
        - **BQ4 — Limit & Utilisasi:** Limit `<=50K` berisiko tertinggi (**31,79%**) dibanding `>350K` (**13,35%**). Utilisasi `>100% (Over-limit)` mencapai **30,07%**, sementara kelompok `0% (No Bill)` juga tinggi (**24,75%**) sehingga perlu dipantau terpisah.
        - **BQ5 — Roll Rate (Transisi Antar Bucket):** Nasabah `Revolving (Current)` umumnya bertahan lancar (**88,87%** tetap) dan **6,07%** memburuk; namun di `DPD 2M`, **58,05%** bertahan dan **6,33%** jatuh ke `DPD 3M+`.
        - **BQ6 — Konsentrasi Eksposur (HHI):** Dimensi dengan `hhi_normalized` tertinggi adalah `PAY_BUCKET_SEP` (**0,5008**, didominasi *Revolving Current* 75,17%) dan `BEHAVIOR_SEGMENT` (**0,3907**, *Revolver* 68,28%).
        """
    )

    corr_items = eda_meta.get("top_correlations", {})
    if corr_items:
        fig_c = go.Figure(
            go.Bar(
                y=list(corr_items.keys())[::-1],
                x=list(corr_items.values())[::-1],
                orientation="h",
                marker_color=COLORS["teal"],
                text=[f"+{v:.4f}" for v in list(corr_items.values())[::-1]],
                textposition="outside",
            )
        )
        fig_c.update_layout(xaxis_title="Korelasi Pearson terhadap DEFAULT_NEXT_MONTH", xaxis_range=[0, 0.48])
        style_plotly(fig_c, height=310, title="Top 12 Korelasi Pearson Fitur terhadap Gagal Bayar (6 Teratas = Fitur Perilaku M3)")
        st.plotly_chart(fig_c, use_container_width=True)

    if bridge and "cutoff_evaluation" in bridge:
        st.caption("Referensi Cepat Evaluasi Klasik (Holdout Test n = 6.000) tersedia lengkap di Halaman 4 — Policy Simulator & Surveillance.")

render_disclaimer()
