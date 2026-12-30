"""Halaman 4: Policy Simulator interaktif (Bahasa Bank + ML Klasik) & Model Surveillance."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (
    COLORS,
    compute_classification_metrics,
    compute_cutoff_sweep,
    df_to_csv_bytes,
    fmt_int,
    fmt_ntd_compact,
    inject_theme,
    load_core_artifacts,
    render_disclaimer,
    style_plotly,
)

st.set_page_config(page_title="Policy Simulator & Surveillance | Bank AKP", page_icon="🎛️", layout="wide")
inject_theme()

data = load_core_artifacts()
df_all = data["scored"]
metrics_meta = data["metrics"]
bridge = data["bridge"]

champ_m = metrics_meta["holdout_metrics"]["champion"]
base_m = metrics_meta["holdout_metrics"]["baseline_logreg"]
ks_opt = float(champ_m["ks_threshold"])
curves = metrics_meta["curves"]
psi_meta = metrics_meta["psi_summary"]

st.title("Policy Simulator & Model Surveillance")
st.caption(
    "Geser ambang **Cutoff PD** untuk menyeimbangkan pencegahan kerugian (*Expected Loss*) dan beban tim *collection* — "
    "dilengkapi metrik **DA/ML Klasik (Accuracy, Precision, Recall, F1 & Confusion Matrix)** secara *real-time*."
)

# --- Kontrol Interaktif & Tombol Preset (Callback Aman Tanpa StreamlitAPIException) ---
st.session_state.setdefault("sim_cutoff", round(ks_opt, 4))


def _set_cutoff(val: float) -> None:
    st.session_state["sim_cutoff"] = round(float(val), 4)


st.markdown("##### Pintasan Skenario Cutoff PD:")
p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 1.4])
p1.button("0,50 (Standar ML)", on_click=_set_cutoff, args=(0.50,), use_container_width=True)
p2.button(f"{ks_opt:.4f} (KS Optimal)", on_click=_set_cutoff, args=(ks_opt,), use_container_width=True)
p3.button("0,45 (Critical Risk)", on_click=_set_cutoff, args=(0.45,), use_container_width=True)
p4.button("0,25 (High + Critical)", on_click=_set_cutoff, args=(0.25,), use_container_width=True)
with p5:
    scope = st.radio(
        "Cakupan Simulasi",
        ["Holdout Test (n=6.000)", "Seluruh Portofolio (n=30.000)"],
        horizontal=True,
        label_visibility="collapsed",
    )

s1, s2, s3, s4 = st.columns([1.4, 1.0, 1.0, 1.0])
with s1:
    cutoff = st.slider(
        "Ambang Cutoff PD (Intervensi aktif jika PD ≥ cutoff)",
        min_value=0.05,
        max_value=0.80,
        step=0.0001,
        format="%.4f",
        key="sim_cutoff",
    )
with s2:
    lgd_pct = st.slider("Asumsi LGD (% — ilustratif)", 10, 90, 45, 1)
with s3:
    ead_cut_pct = st.slider("Mitigasi EAD / Potong Limit (%)", 0, 50, 20, 5)
with s4:
    pd_drop_pct = st.slider("Asumsi Turun PD via Outreach (%)", 0, 40, 15, 5)

df_sim = df_all.loc[df_all["data_split"] == "test"].copy() if scope.startswith("Holdout") else df_all.copy()
lgd = lgd_pct / 100.0
probs = df_sim["pd_score"].to_numpy(dtype=float)
y_true = df_sim["DEFAULT_NEXT_MONTH"].to_numpy(dtype=int)
ead_arr = df_sim["ead_proxy_sep"].to_numpy(dtype=float)
flagged_mask = probs >= cutoff

el_before_arr = probs * ead_arr * lgd
el_before_total = float(el_before_arr.sum())
ead_flagged = float(ead_arr[flagged_mask].sum())

# Skenario intervensi ilustratif hanya pada nasabah di atas cutoff
ead_after_arr = np.where(flagged_mask, ead_arr * (1 - ead_cut_pct / 100.0), ead_arr)
pd_after_arr = np.where(flagged_mask, probs * (1 - pd_drop_pct / 100.0), probs)
el_after_arr = pd_after_arr * ead_after_arr * lgd
el_after_total = float(el_after_arr.sum())
el_saved = el_before_total - el_after_total
el_saved_pct = (el_saved / el_before_total * 100) if el_before_total > 0 else 0.0

cm_res = compute_classification_metrics(y_true, probs, cutoff, el_before_arr)

# --- KPI Strip Before vs After Policy ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Nasabah Ditindak", fmt_int(cm_res["flagged"]), f"{cm_res['flagged_pct']:.2f}% dari sampel")
k2.metric("EAD Terdampak", fmt_ntd_compact(ead_flagged), f"{cm_res['el_captured_pct']:.1f}% total EL tercakup")
k3.metric("EL Sebelum Kebijakan", fmt_ntd_compact(el_before_total))
k4.metric("EL Sesudah Kebijakan", fmt_ntd_compact(el_after_total))
k5.metric("Estimasi Penghematan EL", fmt_ntd_compact(el_saved), f"-{el_saved_pct:.2f}% (asumsi skenario)")

# --- Dua Bahasa Berdampingan: Credit Risk Bank vs ML Klasik ---
left_col, right_col = st.columns([1.2, 1.0])

with left_col:
    fig_el = go.Figure(
        go.Bar(
            x=["EL Sebelum Intervensi", "EL Sesudah Intervensi", "Penghematan EL (Ilustratif)"],
            y=[el_before_total, el_after_total, el_saved],
            marker_color=[COLORS["critical"], COLORS["navy"], COLORS["teal"]],
            text=[fmt_ntd_compact(el_before_total), fmt_ntd_compact(el_after_total), fmt_ntd_compact(el_saved)],
            textposition="outside",
        )
    )
    fig_el.update_layout(yaxis_title="Estimasi Kerugian (NT$)")
    style_plotly(fig_el, height=265, title=f"Dampak Kebijakan @ Cutoff {cutoff:.4f} (LGD={lgd_pct}%)")
    st.plotly_chart(fig_el, use_container_width=True)

    sweep = compute_cutoff_sweep(y_true, probs, step=0.01)
    fig_sw = go.Figure()
    for col_m, lbl, clr in [
        ("accuracy_pct", "Accuracy", COLORS["navy"]),
        ("precision_pct", "Precision", COLORS["high"]),
        ("recall_pct", "Recall", COLORS["critical"]),
        ("f1_pct", "F1-Score", COLORS["teal"]),
    ]:
        fig_sw.add_scatter(x=sweep["cutoff"], y=sweep[col_m], mode="lines", name=lbl, line=dict(color=clr, width=2.2))
    fig_sw.add_vline(x=cutoff, line_dash="dash", line_color="#0F172A", annotation_text=f"Cutoff {cutoff:.4f}")
    fig_sw.update_layout(xaxis_title="Cutoff PD", yaxis_title="Skor (%)", yaxis_range=[0, 100])
    style_plotly(fig_sw, height=275, title="Trade-off Metrik Klasik terhadap Cutoff PD")
    st.plotly_chart(fig_sw, use_container_width=True)

with right_col:
    st.markdown(f"##### Evaluasi Klasik (DA/ML) @ Cutoff `{cutoff:.4f}`")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{cm_res['accuracy_pct']:.2f}%")
    m2.metric("Precision", f"{cm_res['precision_pct']:.2f}%")
    m3.metric("Recall", f"{cm_res['recall_pct']:.2f}%")
    m4.metric("F1-Score", f"{cm_res['f1_pct']:.2f}%")

    cm_mat = [[cm_res["TN"], cm_res["FP"]], [cm_res["FN"], cm_res["TP"]]]
    cm_txt = [
        [f"TN<br>{cm_res['TN']:,}<br>(Aman & tepat)", f"FP<br>{cm_res['FP']:,}<br>(Salah tangkap)"],
        [f"FN<br>{cm_res['FN']:,}<br>(Macet terlewat)", f"TP<br>{cm_res['TP']:,}<br>(Macet tertangkap)"],
    ]
    fig_cm = go.Figure(
        go.Heatmap(
            z=cm_mat,
            x=["Pred 0: Aman", "Pred 1: Tindak"],
            y=["Aktual 0: Lancar", "Aktual 1: Default"],
            colorscale=[[0.0, "#EFF6FF"], [0.5, "#60A5FA"], [1.0, "#0F2942"]],
            showscale=False,
            text=cm_txt,
            texttemplate="%{text}",
            textfont=dict(size=12),
            hovertemplate="%{y} vs %{x}: <b>%{z:,} akun</b><extra></extra>",
        )
    )
    fig_cm.update_yaxes(autorange="reversed")
    style_plotly(fig_cm, height=280, title=f"Confusion Matrix 2×2 ({scope})")
    st.plotly_chart(fig_cm, use_container_width=True)

    st.caption(
        f"Membaca hasil @ `{cutoff:.4f}`: dari **{cm_res['flagged']:,}** nasabah yang ditandai, "
        f"**{cm_res['TP']:,}** memang gagal bayar (*Precision {cm_res['precision_pct']:.1f}%*), dan "
        f"model berhasil menangkap **{cm_res['recall_pct']:.1f}%** dari seluruh kejadian gagal bayar aktual."
    )

# --- Tabel Pembanding Skenario Benchmark (dari bridge_summary.json) ---
if bridge and "cutoff_evaluation" in bridge:
    with st.expander("Tabel Benchmark Skenario Cutoff (Holdout Test n = 6.000 — bridge_summary.json)"):
        bdf = pd.DataFrame(bridge["cutoff_evaluation"])
        st.dataframe(
            bdf.style.format(
                {
                    "cutoff": "{:.4f}",
                    "ditindak": "{:,.0f}",
                    "ditindak_pct": "{:.2f}%",
                    "accuracy_pct": "{:.2f}%",
                    "precision_pct": "{:.2f}%",
                    "recall_pct": "{:.2f}%",
                    "f1_pct": "{:.2f}%",
                    "el_tercakup_pct": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# --- Daftar Prioritas Early Collection & Export CSV ---
st.subheader("Daftar Prioritas Intervensi / Early Collection (Diurutkan dari EL Proxy Terbesar)")
action_cols = [
    "ID", "data_split", "risk_tier", "pd_score", "LIMIT_BAL", "ead_proxy_sep",
    "util_latest", "delinq_count_6m", "PAY_0", "BEHAVIOR_SEGMENT", "DEFAULT_NEXT_MONTH",
]
prio_df = df_sim.loc[flagged_mask, action_cols].copy()
prio_df["el_proxy_active_lgd"] = prio_df["pd_score"] * prio_df["ead_proxy_sep"] * lgd
prio_df = prio_df.sort_values("el_proxy_active_lgd", ascending=False).reset_index(drop=True)

st.dataframe(
    prio_df.head(100).style.format(
        {
            "pd_score": "{:.2%}",
            "LIMIT_BAL": "NT$ {:,.0f}",
            "ead_proxy_sep": "NT$ {:,.0f}",
            "el_proxy_active_lgd": "NT$ {:,.0f}",
            "util_latest": "{:.1%}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
st.download_button(
    f"Unduh Seluruh Daftar Prioritas ({len(prio_df):,} Akun, CSV)",
    data=df_to_csv_bytes(prio_df),
    file_name=f"bank_akp_priority_collection_cutoff_{cutoff:.4f}.csv",
    mime="text/csv",
    disabled=prio_df.empty,
)

st.divider()

# --- Bagian 2: Model Surveillance & Diagnostik Kalibrasi (Frozen Holdout n=6.000) ---
st.subheader("Model Surveillance & Validasi Teknis (Holdout Test Beku, n = 6.000)")
df_test_only = df_all.loc[df_all["data_split"] == "test"]
dot_test = compute_classification_metrics(
    df_test_only["DEFAULT_NEXT_MONTH"].to_numpy(dtype=int),
    df_test_only["pd_score"].to_numpy(dtype=float),
    cutoff,
)

t1, t2 = st.columns(2)
with t1:
    rc = pd.DataFrame(curves["roc_champion"])
    rb = pd.DataFrame(curves["roc_baseline"])
    fig_roc = go.Figure()
    fig_roc.add_scatter(x=rc["x"], y=rc["y"], name=f"Champion (AUC={champ_m['roc_auc']:.4f})", line=dict(color=COLORS["teal"], width=2.6))
    fig_roc.add_scatter(x=rb["x"], y=rb["y"], name=f"LogReg (AUC={base_m['roc_auc']:.4f})", line=dict(color="#94A3B8", width=2, dash="dash"))
    fig_roc.add_scatter(x=[0, 1], y=[0, 1], name="Acak", line=dict(color="#CBD5E1", dash="dot"), showlegend=False)
    fig_roc.add_scatter(
        x=[dot_test["fpr"]],
        y=[dot_test["tpr"]],
        mode="markers",
        name=f"Cutoff {cutoff:.4f}",
        marker=dict(size=12, color=COLORS["critical"], symbol="diamond"),
    )
    fig_roc.update_layout(xaxis_title="False Positive Rate (FPR)", yaxis_title="True Positive Rate (Recall)")
    style_plotly(fig_roc, height=340, title="ROC Curve (Holdout Test n = 6.000)")
    st.plotly_chart(fig_roc, use_container_width=True)

with t2:
    prc = pd.DataFrame(curves["pr_champion"])
    fig_pr = go.Figure()
    fig_pr.add_scatter(x=prc["x"], y=prc["y"], name=f"Champion (PR-AUC={champ_m['pr_auc']:.4f})", line=dict(color=COLORS["navy"], width=2.6))
    fig_pr.add_hline(y=champ_m["observed_default_rate"], line_dash="dash", line_color="#94A3B8", annotation_text=f"Baseline ({champ_m['observed_default_rate']:.2%})")
    fig_pr.add_scatter(
        x=[dot_test["recall_pct"] / 100.0],
        y=[dot_test["precision_pct"] / 100.0],
        mode="markers",
        name=f"Cutoff {cutoff:.4f}",
        marker=dict(size=12, color=COLORS["critical"], symbol="diamond"),
    )
    fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.02])
    style_plotly(fig_pr, height=340, title="Precision–Recall Curve (Holdout Test n = 6.000)")
    st.plotly_chart(fig_pr, use_container_width=True)

t3, t4 = st.columns(2)
with t3:
    cc = pd.DataFrame(curves["calibration_champion"])
    cb = pd.DataFrame(curves["calibration_baseline"])
    fig_cal = go.Figure()
    fig_cal.add_scatter(x=cc["mean_pred_pd"], y=cc["observed_dr"], mode="lines+markers", name=f"Champion (Brier={champ_m['brier_score']:.5f})", line=dict(color=COLORS["teal"], width=2.5))
    fig_cal.add_scatter(x=cb["mean_pred_pd"], y=cb["observed_dr"], mode="lines+markers", name=f"LogReg (Brier={base_m['brier_score']:.5f})", line=dict(color="#94A3B8", width=2, dash="dash"))
    fig_cal.add_scatter(x=[0, 0.8], y=[0, 0.8], mode="lines", name="Kalibrasi Sempurna", line=dict(color="#CBD5E1", dash="dot"))
    fig_cal.update_layout(xaxis_title="Rata-rata Prediksi PD", yaxis_title="Default Rate Aktual")
    style_plotly(fig_cal, height=340, title="Calibration Curve (10 Quantile Bins)")
    st.plotly_chart(fig_cal, use_container_width=True)

with t4:
    ks_df = pd.DataFrame(curves["ks_deciles"])
    fig_ks = go.Figure()
    fig_ks.add_scatter(x=ks_df["decile"], y=ks_df["cum_bad_pct"] * 100, mode="lines+markers", name="Kumulatif % Default", line=dict(color=COLORS["critical"], width=2.5))
    fig_ks.add_scatter(x=ks_df["decile"], y=ks_df["cum_good_pct"] * 100, mode="lines+markers", name="Kumulatif % Lancar", line=dict(color=COLORS["teal"], width=2.5))
    fig_ks.update_layout(xaxis_title="Desil Skor PD (1 = Paling Berisiko)", yaxis_title="Kumulatif (%)", xaxis=dict(dtick=1))
    style_plotly(fig_ks, height=340, title=f"KS Separation by Decile (Max KS = {champ_m['ks_stat']:.4f})")
    st.plotly_chart(fig_ks, use_container_width=True)

# --- PSI Monitoring ---
psi_rows = [{"feature": "pd_score (Skor Output)", "psi": psi_meta["pd_score_psi"], "status": psi_meta["status"]}] + psi_meta["features"]
psi_df = pd.DataFrame(psi_rows).sort_values("psi", ascending=True)
fig_psi = go.Figure(
    go.Bar(
        y=psi_df["feature"],
        x=psi_df["psi"],
        orientation="h",
        marker_color=[COLORS["critical"] if v >= 0.25 else (COLORS["high"] if v >= 0.10 else COLORS["low"]) for v in psi_df["psi"]],
        text=[f"{v:.5f}" for v in psi_df["psi"]],
        textposition="outside",
    )
)
fig_psi.add_vline(x=0.10, line_dash="dash", line_color=COLORS["high"], annotation_text="0.10 (Monitor)")
fig_psi.add_vline(x=0.25, line_dash="dash", line_color=COLORS["critical"], annotation_text="0.25 (Retrain)")
fig_psi.update_layout(xaxis_title="Nilai PSI", xaxis_range=[0, max(psi_df["psi"].max() * 1.4, 0.12)])
style_plotly(fig_psi, height=340, title="Population Stability Index (PSI): Train OOF vs Holdout Test")
st.plotly_chart(fig_psi, use_container_width=True)
st.caption(f"Catatan PSI: {psi_meta['note']}")

render_disclaimer()
