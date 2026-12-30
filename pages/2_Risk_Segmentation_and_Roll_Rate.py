"""Halaman 2: Analisis Roll Rate (transisi DPD) dan segmentasi risiko portofolio."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (
    COLORS,
    TIER_COLOR_MAP,
    TIER_ORDER,
    df_to_csv_bytes,
    inject_theme,
    load_core_artifacts,
    render_disclaimer,
    render_sidebar_filters,
    resolve_col,
    sort_categorical_frame,
    style_plotly,
)

st.set_page_config(page_title="Risk Segmentation & Roll Rate | Bank AKP", page_icon="🔄", layout="wide")
inject_theme()

data = load_core_artifacts()
df_all = data["scored"]
rr_raw = data["roll_rate"]

df = render_sidebar_filters(df_all)

st.title("Risk Segmentation & Roll Rate")
st.caption("Analisis perpindahan keterlambatan bulanan (Roll Rate) serta profil risiko lintas segmen demografi dan perilaku.")

if df.empty:
    st.warning("Tidak ada nasabah yang cocok dengan kombinasi filter sidebar. Klik **Reset Filter**.")
    st.stop()

# --- Bagian A: Matriks Roll Rate (Transisi Bucket DPD) ---
st.subheader("1. Matriks Roll Rate — Perpindahan Status Pembayaran (Apr–Sep 2005)")

to_bucket_col = resolve_col(rr_raw, ["to_bucket", "next_bucket", "target_bucket"])
count_col = resolve_col(rr_raw, ["transition_count", "pair_count", "n_accounts", "count", "from_count", "obs"], required=False)

tt_options = sorted(rr_raw["transition_type"].unique().tolist())
if "Overall_5Pair_Avg" in tt_options:
    tt_options.remove("Overall_5Pair_Avg")
    tt_options = ["Overall_5Pair_Avg"] + tt_options

col_rr_ctrl, _ = st.columns([1.2, 2.0])
with col_rr_ctrl:
    chosen_tt = st.selectbox(
        "Pilih Periode Transisi Roll Rate",
        tt_options,
        format_func=lambda x: "Rata-rata 5 Pasangan Bulan (Overall)" if x == "Overall_5Pair_Avg" else x,
    )

rr_sub = rr_raw.loc[rr_raw["transition_type"] == chosen_tt].copy()
from_buckets = rr_sub.sort_values("from_order")["from_bucket"].drop_duplicates().tolist()
to_buckets = rr_sub.sort_values("to_order")[to_bucket_col].drop_duplicates().tolist()

mat_pct = (
    rr_sub.pivot_table(index="from_bucket", columns=to_bucket_col, values="transition_rate", aggfunc="sum", fill_value=0.0)
    .reindex(index=from_buckets, columns=to_buckets, fill_value=0.0)
    .mul(100)
)

col_hm, col_dir = st.columns([1.35, 1.0])

with col_hm:
    fig_hm = go.Figure(
        go.Heatmap(
            z=mat_pct.to_numpy(),
            x=mat_pct.columns.tolist(),
            y=mat_pct.index.tolist(),
            colorscale=[[0.0, "#F1F5F9"], [0.2, "#CCFBF1"], [0.5, "#FDE68A"], [0.8, "#F87171"], [1.0, "#991B1B"]],
            zmin=0,
            zmax=100,
            text=[[f"{v:.1f}%" for v in row] for row in mat_pct.to_numpy()],
            texttemplate="%{text}",
            textfont=dict(size=11, color="#0F172A"),
            colorbar=dict(title="Transisi (%)"),
            hovertemplate="Dari: <b>%{y}</b><br>Ke: <b>%{x}</b><br>Persentase: <b>%{z:.2f}%</b><extra></extra>",
        )
    )
    fig_hm.update_yaxes(autorange="reversed", title="Status Bulan t")
    fig_hm.update_xaxes(title="Status Bulan t+1", side="bottom")
    style_plotly(fig_hm, height=370, title=f"Matriks Transisi DPD — {chosen_tt}")
    st.plotly_chart(fig_hm, use_container_width=True)

with col_dir:
    rr_dir = rr_sub.copy()
    rr_dir["arah"] = np.select(
        [rr_dir["to_order"] < rr_dir["from_order"], rr_dir["to_order"] == rr_dir["from_order"]],
        ["Membaik", "Tetap"],
        default="Memburuk",
    )
    dir_piv = (
        rr_dir.pivot_table(index=["from_order", "from_bucket"], columns="arah", values="transition_rate", aggfunc="sum", fill_value=0.0)
        .mul(100)
        .reset_index()
        .sort_values("from_order")
    )
    for col_name in ["Membaik", "Tetap", "Memburuk"]:
        if col_name not in dir_piv.columns:
            dir_piv[col_name] = 0.0

    fig_dir = go.Figure()
    for lbl, clr in [("Membaik", COLORS["low"]), ("Tetap", "#94A3B8"), ("Memburuk", COLORS["critical"])]:
        fig_dir.add_bar(
            y=dir_piv["from_bucket"],
            x=dir_piv[lbl],
            name=lbl,
            orientation="h",
            marker_color=clr,
            text=[f"{v:.0f}%" if v >= 8 else "" for v in dir_piv[lbl]],
            textposition="inside",
        )
    fig_dir.update_layout(barmode="stack", xaxis_title="Komposisi (%)", xaxis_range=[0, 100])
    fig_dir.update_yaxes(autorange="reversed")
    style_plotly(fig_dir, height=370, title="Arah Perpindahan per Status Awal (%)")
    st.plotly_chart(fig_dir, use_container_width=True)

st.caption(
    "Catatan data: Nilai Roll Rate dihitung pada seluruh 30.000 nasabah (M2 DuckDB SQL). Pada dataset UCI, "
    "kode keterlambatan `1` (DPD 1M) sangat jarang muncul pada kolom historis `PAY_2..PAY_6`, sehingga baris "
    "`DPD 1M` pada rata-rata 5 pasangan terlihat 100% tetap karena keterbatasan observasi pada bulan historis."
)

st.divider()

# --- Bagian B: Perbandingan Risiko Antar Segmen (Cross-Filtered) ---
st.subheader("2. Perbandingan Risiko Antar Segmen (Mengikuti Filter Sidebar)")

DIM_LABELS = {
    "PAY_BUCKET_SEP": "Status Bayar Terakhir (PAY_0)",
    "BEHAVIOR_SEGMENT": "Segmen Perilaku 6 Bulan",
    "LIMIT_BAND": "Kelompok Limit Kredit",
    "UTIL_BAND": "Kelompok Utilisasi",
    "AGE_BAND": "Kelompok Usia",
    "EDUCATION_LABEL": "Tingkat Pendidikan",
    "MARRIAGE_LABEL": "Status Pernikahan",
    "SEX_LABEL": "Jenis Kelamin",
}
selected_dim = st.selectbox("Pilih Dimensi Segmentasi", list(DIM_LABELS.keys()), format_func=lambda k: DIM_LABELS[k])

seg = (
    df.groupby(selected_dim, as_index=False)
    .agg(
        nasabah=("ID", "size"),
        ead_proxy=("ead_proxy_sep", "sum"),
        avg_pd_pct=("pd_score", lambda s: s.mean() * 100),
        default_rate_pct=("DEFAULT_NEXT_MONTH", lambda s: s.mean() * 100),
        el_proxy=("el_proxy_lgd45", "sum"),
    )
)
total_ead_f = float(df["ead_proxy_sep"].sum())
seg["porsi_nasabah_pct"] = seg["nasabah"] / len(df) * 100
seg["porsi_ead_pct"] = (seg["ead_proxy"] / total_ead_f * 100) if total_ead_f > 0 else 0.0
seg = sort_categorical_frame(seg, selected_dim)

baseline_dr_all = float(df_all["DEFAULT_NEXT_MONTH"].mean() * 100)

col_s1, col_s2 = st.columns([1.15, 1.0])

with col_s1:
    fig_seg = go.Figure()
    fig_seg.add_bar(
        x=seg[selected_dim].astype(str),
        y=seg["default_rate_pct"],
        name="Default Rate Aktual (%)",
        marker_color=COLORS["navy"],
        text=[f"{v:.1f}%" for v in seg["default_rate_pct"]],
        textposition="outside",
        customdata=seg[["nasabah", "porsi_ead_pct"]],
        hovertemplate="<b>%{x}</b><br>Default Rate: %{y:.2f}%<br>Nasabah: %{customdata[0]:,}<br>Porsi EAD: %{customdata[1]:.2f}%<extra></extra>",
    )
    fig_seg.add_scatter(
        x=seg[selected_dim].astype(str),
        y=seg["avg_pd_pct"],
        mode="markers+lines",
        name="Rata-rata PD Model (%)",
        marker=dict(size=10, color=COLORS["teal"], line=dict(width=1.5, color="#FFFFFF")),
        line=dict(color=COLORS["teal"], width=2, dash="dash"),
    )
    fig_seg.add_hline(
        y=baseline_dr_all,
        line_dash="dot",
        line_color=COLORS["critical"],
        annotation_text=f"Baseline Total ({baseline_dr_all:.2f}%)",
    )
    fig_seg.update_layout(yaxis_title="Persentase (%)")
    style_plotly(fig_seg, height=370, title=f"Default Rate Aktual vs Rata-rata PD — {DIM_LABELS[selected_dim]}")
    st.plotly_chart(fig_seg, use_container_width=True)

with col_s2:
    sample_n = min(2000, len(df))
    scatter_df = df.sample(n=sample_n, random_state=42) if len(df) > sample_n else df
    fig_sc = go.Figure()
    for tier in TIER_ORDER:
        sub = scatter_df.loc[scatter_df["risk_tier"] == tier]
        if sub.empty:
            continue
        fig_sc.add_scattergl(
            x=sub["util_latest"] * 100,
            y=sub["pd_score"] * 100,
            mode="markers",
            name=tier,
            marker=dict(size=5.5, color=TIER_COLOR_MAP[tier], opacity=0.55),
            customdata=sub[["ID", "LIMIT_BAL", "delinq_count_6m"]],
            hovertemplate=(
                "ID %{customdata[0]}<br>Utilisasi: %{x:.1f}%<br>PD: %{y:.2f}%<br>"
                "Limit: NT$ %{customdata[1]:,.0f}<br>Bulan Telat (6m): %{customdata[2]}<extra></extra>"
            ),
        )
    fig_sc.update_layout(xaxis_title="Utilisasi Terbaru (% — di-clip 200%)", yaxis_title="Skor PD Model (%)")
    style_plotly(fig_sc, height=370, title=f"Sebaran Utilisasi vs Skor PD (sampel n = {sample_n:,})")
    st.plotly_chart(fig_sc, use_container_width=True)

st.markdown(f"#### Tabel Detail Segmen: {DIM_LABELS[selected_dim]}")
st.dataframe(
    seg.style.format(
        {
            "nasabah": "{:,.0f}",
            "ead_proxy": "NT$ {:,.0f}",
            "el_proxy": "NT$ {:,.0f}",
            "porsi_nasabah_pct": "{:.2f}%",
            "porsi_ead_pct": "{:.2f}%",
            "avg_pd_pct": "{:.2f}%",
            "default_rate_pct": "{:.2f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
st.download_button(
    f"Unduh Ringkasan Segmen {selected_dim} (CSV)",
    data=df_to_csv_bytes(seg),
    file_name=f"bank_akp_segment_{selected_dim.lower()}.csv",
    mime="text/csv",
)

render_disclaimer()
