"""Halaman 3: Inspeksi skor PD & SHAP lokal per nasabah serta simulasi What-If via model_pipeline.joblib."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils import (
    COLORS,
    MONTH_SPECS,
    PAY_STATUS_LABEL,
    TIER_COLOR_MAP,
    TIER_ORDER,
    assign_risk_tier,
    compute_behavior_features,
    df_to_csv_bytes,
    extract_predictor,
    fmt_ntd_compact,
    get_action_map,
    inject_theme,
    load_core_artifacts,
    load_model_bundle,
    render_disclaimer,
    resolve_col,
    style_plotly,
)

st.set_page_config(page_title="Individual Scoring & SHAP | Bank AKP", page_icon="🔍", layout="wide")
inject_theme()

data = load_core_artifacts()
df_all = data["scored"]
shap_df = data["shap_local"]
metrics_meta = data["metrics"]
action_map = get_action_map(metrics_meta)
shap_meta = metrics_meta["shap_summary"]
feature_cols = (
    metrics_meta["champion_model"]["categorical_cols"] + metrics_meta["champion_model"]["numeric_cols"]
)

# Resolusi skema kolom shap_data.parquet secara adaptif
shap_id_col = resolve_col(shap_df, ["ID", "id", "customer_id"], required=False)
shap_feat_col = resolve_col(shap_df, ["feature", "feature_name", "col", "variable"], required=False)
shap_val_col = resolve_col(shap_df, ["shap_value", "shap_val", "contribution", "value_shap"], required=False)
shap_fval_col = resolve_col(shap_df, ["feature_value", "feat_value", "original_value", "value"], required=False)
shap_long_ok = all(c is not None for c in [shap_id_col, shap_feat_col, shap_val_col])
local_shap_ids = set(shap_df[shap_id_col].unique().tolist()) if shap_long_ok else set()


def make_pd_gauge(pd_pct: float, tier_label: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pd_pct,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 34, "color": "#0F2942"}},
            title={"text": f"Risk Tier: <b>{tier_label}</b>", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": TIER_COLOR_MAP.get(tier_label, COLORS["navy"]), "thickness": 0.28},
                "steps": [
                    {"range": [0, 12], "color": "#D1FAE5"},
                    {"range": [12, 25], "color": "#DBEAFE"},
                    {"range": [25, 45], "color": "#FEF3C7"},
                    {"range": [45, 100], "color": "#FEE2E2"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 3}, "value": pd_pct},
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=24, r=24, t=42, b=16), paper_bgcolor="#FFFFFF")
    return fig


def make_customer_history_chart(row: pd.Series) -> go.Figure:
    months = [m[0] for m in MONTH_SPECS]
    bills = [float(row[m[2]]) for m in MONTH_SPECS]
    pays = [float(row[m[3]]) for m in MONTH_SPECS]
    dpds = [int(row[m[1]]) for m in MONTH_SPECS]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=months, y=bills, name="Tagihan (NT$)", marker_color=COLORS["navy"], secondary_y=False)
    fig.add_bar(x=months, y=pays, name="Pembayaran (NT$)", marker_color=COLORS["teal"], secondary_y=False)
    fig.add_scatter(
        x=months,
        y=dpds,
        name="Kode PAY (DPD)",
        mode="lines+markers+text",
        line=dict(color=COLORS["critical"], width=2.5),
        text=[str(d) for d in dpds],
        textposition="top center",
        secondary_y=True,
    )
    fig.update_layout(barmode="group")
    style_plotly(fig, height=320, title="Riwayat 6 Bulan: Tagihan, Pembayaran & Status PAY (Apr–Sep 2005)")
    fig.update_yaxes(title_text="Nominal (NT$)", secondary_y=False)
    fig.update_yaxes(title_text="Kode PAY (-2 s.d. 8)", secondary_y=True, showgrid=False)
    return fig


st.title("Individual Scoring & Explainability (SHAP)")
st.caption("Inspeksi alasan di balik skor PD tiap nasabah berbasis TreeExplainer (log-odds) serta simulasi profil What-If.")

tab_inspect, tab_whatif = st.tabs(["🔎 Inspeksi Nasabah Portofolio", "🧪 Simulasi Profil Baru (What-If)"])

# === TAB 1: INSPEKSI NASABAH ===
with tab_inspect:
    cf1, cf2, cf3 = st.columns([1.0, 1.0, 1.2])
    with cf1:
        tier_pick = st.selectbox("Filter Risk Tier", ["Semua"] + TIER_ORDER, index=4)
    with cf2:
        only_shap = st.checkbox(
            f"Hanya nasabah dengan SHAP lokal ({len(local_shap_ids):,} sampel)",
            value=bool(local_shap_ids),
            disabled=not bool(local_shap_ids),
        )

    cand_df = df_all.copy()
    if tier_pick != "Semua":
        cand_df = cand_df.loc[cand_df["risk_tier"] == tier_pick]
    if only_shap and local_shap_ids:
        cand_df = cand_df.loc[cand_df["ID"].isin(local_shap_ids)]
    cand_df = cand_df.sort_values("el_proxy_lgd45", ascending=False)

    if cand_df.empty:
        st.warning("Tidak ada nasabah pada filter ini. Hilangkan centang SHAP lokal atau ganti Risk Tier.")
        st.stop()

    id_options = cand_df["ID"].head(500).tolist()
    with cf3:
        selected_id = st.selectbox(
            "Pilih ID Nasabah (diurutkan dari EL terbesar, maks 500 teratas)",
            id_options,
            format_func=lambda cid: f"ID {cid} — PD {cand_df.loc[cand_df['ID'] == cid, 'pd_score'].iloc[0]:.1%}",
        )

    cust = df_all.loc[df_all["ID"] == selected_id].iloc[0]
    cust_pd = float(cust["pd_score"])
    cust_tier = str(cust["risk_tier"])

    col_g, col_info = st.columns([1.0, 1.35])
    with col_g:
        st.plotly_chart(make_pd_gauge(cust_pd * 100, cust_tier), use_container_width=True)
    with col_info:
        m1, m2, m3 = st.columns(3)
        m1.metric("Limit Kredit", fmt_ntd_compact(float(cust["LIMIT_BAL"])))
        m2.metric("EAD Proxy (Sep)", fmt_ntd_compact(float(cust["ead_proxy_sep"])))
        m3.metric("EL Proxy (LGD 45%)", fmt_ntd_compact(float(cust["el_proxy_lgd45"])))

        m4, m5, m6 = st.columns(3)
        m4.metric("Utilisasi Terbaru", f"{float(cust['util_latest']) * 100:.1f}%")
        m5.metric("Bulan Telat (6m)", f"{int(cust['delinq_count_6m'])} bln (berat: {int(cust['severe_delinq_count_6m'])})")
        m6.metric("Status Aktual / Split", "Default (1)" if int(cust["DEFAULT_NEXT_MONTH"]) == 1 else "Lancar (0)", f"Split: {cust['data_split']}")

        st.markdown(
            f"""
            <div class="akp-callout">
                <strong>Rekomendasi Aksi ({cust_tier}):</strong> {action_map.get(cust_tier, '-')}
                <br><small>Segmen: <b>{cust['BEHAVIOR_SEGMENT']}</b> | Pendidikan: {cust['EDUCATION_LABEL']} |
                Usia: {int(cust['AGE'])} thn | PAY_0: {PAY_STATUS_LABEL.get(min(max(int(cust['PAY_0']), -2), 3), str(int(cust['PAY_0'])))}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_sh, col_hs = st.columns(2)

    with col_sh:
        if shap_long_ok and selected_id in local_shap_ids:
            cs = shap_df.loc[shap_df[shap_id_col] == selected_id].copy()
            cs["abs_s"] = cs[shap_val_col].abs()
            cs = cs.sort_values("abs_s", ascending=True).tail(12)
            labels = [
                f"{f} ({v:,.2f})" if shap_fval_col and pd.notna(v) else str(f)
                for f, v in zip(cs[shap_feat_col], cs[shap_fval_col] if shap_fval_col else [None] * len(cs))
            ]
            fig_sh = go.Figure(
                go.Bar(
                    y=labels,
                    x=cs[shap_val_col],
                    orientation="h",
                    marker_color=[COLORS["critical"] if v > 0 else COLORS["teal"] for v in cs[shap_val_col]],
                    text=[f"{v:+.3f}" for v in cs[shap_val_col]],
                    textposition="outside",
                )
            )
            fig_sh.add_vline(x=0, line_color="#475569", line_width=1.2)
            fig_sh.update_layout(xaxis_title="Kontribusi SHAP (log-odds; merah = naikkan risiko)")
            style_plotly(
                fig_sh,
                height=340,
                title=f"SHAP Lokal ID {selected_id} (base_value = {shap_meta['base_value']:.3f})",
            )
            st.plotly_chart(fig_sh, use_container_width=True)
        else:
            st.info(
                f"SHAP lokal hanya disimpan untuk sampel {shap_meta['sample_size_local_customers']:,} nasabah "
                "agar ukuran artefak tetap ringan. Lihat faktor pendorong global di bagian bawah halaman."
            )

    with col_hs:
        st.plotly_chart(make_customer_history_chart(cust), use_container_width=True)

    export_cust = pd.DataFrame([cust[feature_cols + ["ID", "pd_score", "risk_tier", "ead_proxy_sep", "el_proxy_lgd45", "DEFAULT_NEXT_MONTH"]]])
    st.download_button(
        f"Unduh Profil & Skor ID {selected_id} (CSV)",
        data=df_to_csv_bytes(export_cust),
        file_name=f"bank_akp_customer_{selected_id}.csv",
        mime="text/csv",
    )

# === TAB 2: SIMULASI WHAT-IF VIA JOBLIB ===
with tab_whatif:
    bundle, model_err = load_model_bundle()
    predictor = extract_predictor(bundle)
    if predictor is None:
        st.warning(
            f"Simulasi live tidak tersedia karena `model_pipeline.joblib` gagal diekstrak. "
            f"Detail: {model_err or 'Estimator predict_proba tidak ditemukan.'}"
        )
    else:
        st.caption(
            "Ubah profil limit, status keterlambatan (`PAY_0..PAY_6`), atau nominal tagihan/pembayaran untuk melihat "
            "perubahan **PD terkalibrasi secara langsung** dari `model_pipeline.joblib` (27 fitur perilaku dihitung ulang otomatis)."
        )

        # Default awal di session_state agar tombol "Muat dari Nasabah Terpilih" bersih
        default_row = df_all.loc[df_all["ID"] == selected_id].iloc[0]

        def _load_from_selected() -> None:
            r = df_all.loc[df_all["ID"] == selected_id].iloc[0]
            st.session_state["wi_limit"] = int(r["LIMIT_BAL"])
            st.session_state["wi_age"] = int(r["AGE"])
            st.session_state["wi_sex"] = int(r["SEX"])
            st.session_state["wi_edu"] = int(r["EDUCATION"])
            st.session_state["wi_mar"] = int(r["MARRIAGE"])
            for p_col in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
                st.session_state[f"wi_{p_col}"] = int(r[p_col])
            for i in range(1, 7):
                st.session_state[f"wi_BILL_{i}"] = float(r[f"BILL_AMT{i}"])
                st.session_state[f"wi_PAYA_{i}"] = float(r[f"PAY_AMT{i}"])
            st.session_state["wi_ref_pd"] = float(r["pd_score"])
            st.session_state["wi_ref_label"] = f"ID {int(r['ID'])}"

        if "wi_limit" not in st.session_state:
            _load_from_selected()

        st.button(
            f"Muat Ulang Profil dari ID Terpilih ({int(default_row['ID'])})",
            on_click=_load_from_selected,
        )

        with st.form("whatif_form"):
            st.markdown("**Demografi & Limit Kredit**")
            d1, d2, d3, d4, d5 = st.columns(5)
            wi_limit = d1.number_input("LIMIT_BAL (NT$)", min_value=10000, max_value=1000000, step=10000, key="wi_limit")
            wi_age = d2.number_input("AGE (Tahun)", min_value=18, max_value=85, step=1, key="wi_age")
            wi_sex = d3.selectbox("SEX", [1, 2], format_func=lambda x: "Male (1)" if x == 1 else "Female (2)", key="wi_sex")
            wi_edu = d4.selectbox(
                "EDUCATION",
                [1, 2, 3, 4],
                format_func=lambda x: {1: "Grad School", 2: "University", 3: "High School", 4: "Others/Unknown"}[x],
                key="wi_edu",
            )
            wi_mar = d5.selectbox(
                "MARRIAGE",
                [1, 2, 3],
                format_func=lambda x: {1: "Married", 2: "Single", 3: "Others/Unknown"}[x],
                key="wi_mar",
            )

            st.markdown("**Status Pembayaran 6 Bulan (`-2`=No Cons, `-1`=Paid in Full, `0`=Revolving, `1..8`=Telat bulan)**")
            p_cols = st.columns(6)
            pay_inputs = {}
            for idx, (m_lbl, p_col, _, _) in enumerate(reversed(MONTH_SPECS)):
                pay_inputs[p_col] = p_cols[idx].number_input(
                    f"{p_col} ({m_lbl[:3]})", min_value=-2, max_value=8, step=1, key=f"wi_{p_col}"
                )

            st.markdown("**Nominal Tagihan (`BILL_AMT`) & Pembayaran (`PAY_AMT`) — Sep (1) s.d. Apr (6)**")
            b_cols = st.columns(6)
            pa_cols = st.columns(6)
            bill_inputs = {}
            paya_inputs = {}
            for i in range(1, 7):
                bill_inputs[f"BILL_AMT{i}"] = b_cols[i - 1].number_input(f"BILL_AMT{i}", step=5000.0, key=f"wi_BILL_{i}")
                paya_inputs[f"PAY_AMT{i}"] = pa_cols[i - 1].number_input(f"PAY_AMT{i}", min_value=0.0, step=2000.0, key=f"wi_PAYA_{i}")

            submitted = st.form_submit_button("Hitung Skor PD Simulasi", type="primary", use_container_width=True)

        if submitted:
            raw_in = {
                "LIMIT_BAL": wi_limit,
                "AGE": wi_age,
                "SEX": wi_sex,
                "EDUCATION": wi_edu,
                "MARRIAGE": wi_mar,
                **pay_inputs,
                **bill_inputs,
                **paya_inputs,
            }
            X_sim = compute_behavior_features(raw_in, feature_cols)
            try:
                sim_pd = float(predictor.predict_proba(X_sim)[0, 1])
                sim_tier = assign_risk_tier(sim_pd, metrics_meta)
                ref_pd = float(st.session_state.get("wi_ref_pd", sim_pd))
                sim_ead = max(float(bill_inputs["BILL_AMT1"]), 0.0)
                sim_el = sim_pd * sim_ead * float(metrics_meta.get("default_lgd_assumption", 0.45))

                sc1, sc2, sc3 = st.columns([1.0, 1.0, 1.3])
                with sc1:
                    st.plotly_chart(make_pd_gauge(sim_pd * 100, sim_tier), use_container_width=True)
                with sc2:
                    st.metric("PD Simulasi", f"{sim_pd * 100:.2f}%", f"{(sim_pd - ref_pd) * 100:+.2f} pp vs {st.session_state.get('wi_ref_label', 'referensi')}")
                    st.metric("EL Proxy Simulasi (LGD 45%)", fmt_ntd_compact(sim_el))
                with sc3:
                    st.markdown(
                        f"""
                        <div class="akp-callout">
                            <strong>Keputusan Simulasi ({sim_tier}):</strong><br>{action_map.get(sim_tier, '-')}
                            <br><small><code>util_latest = {float(X_sim['util_latest'].iloc[0]) * 100:.1f}%</code> |
                            <code>delinq_count_6m = {int(X_sim['delinq_count_6m'].iloc[0])}</code> |
                            <code>severe_delinq_6m = {int(X_sim['severe_delinq_count_6m'].iloc[0])}</code></small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception as exc:
                st.error(f"Terjadi kendala saat menjalankan prediksi pada profil simulasi: {exc}")

# --- Referensi Global SHAP Top 20 ---
st.divider()
st.subheader("Top 20 Fitur Pendorong Risiko Global (SHAP TreeExplainer — n = 6.000)")
g20 = pd.DataFrame(shap_meta["global_top20"]).sort_values("mean_abs_shap", ascending=True)
fig_g = go.Figure(
    go.Bar(
        y=g20["feature"],
        x=g20["mean_abs_shap"],
        orientation="h",
        marker_color=[COLORS["critical"] if "Higher PD" in d else COLORS["teal"] for d in g20["risk_direction"]],
        text=[f"{v:.4f}" for v in g20["mean_abs_shap"]],
        textposition="outside",
        customdata=g20["risk_direction"],
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.5f}<br>Arah: %{customdata}<extra></extra>",
    )
)
fig_g.update_layout(xaxis_title="Mean |SHAP Value| (log-odds) — Merah: menaikkan PD, Teal: menurunkan PD")
style_plotly(fig_g, height=480, title="Pengaruh Global Fitur terhadap Skor PD (Model Champion)")
st.plotly_chart(fig_g, use_container_width=True)

render_disclaimer()
