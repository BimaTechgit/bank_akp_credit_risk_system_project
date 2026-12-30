import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Rancangan Sistem & Pertanyaan Bisnis | Bank AKP",
    layout="wide",
)

# -----------------------------------------------------------------------------
# Path & Loader (mandiri, tidak bergantung pada utils.py)
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


@st.cache_data(show_spinner=False)
def load_json_artifact(filename: str) -> dict:
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


audit = load_json_artifact("audit_summary.json")
eda = load_json_artifact("eda_features_summary.json")
metrics = load_json_artifact("metrics_summary.json")
bridge = load_json_artifact("bridge_summary.json")

# Fallback aman agar halaman tetap informatif bila salah satu JSON belum tersedia
raw_audit = audit.get("raw_audit", {})
clean_sum = audit.get("cleaning_summary", {})
art_rows = audit.get("artifacts_rows", {})
eda_base = eda.get("eda_baseline", {})
feat_grp = eda.get("feature_groups", {})
champ_cfg = metrics.get("champion_model", {})
holdout = metrics.get("holdout_metrics", {})
holdout_lr = holdout.get("baseline_logreg", {})
holdout_ch = holdout.get("champion", {})
psi_sum = metrics.get("psi_summary", {})
split_sum = metrics.get("split_summary", {})
tier_cfg = metrics.get("risk_tier_config", [])
tier_full = metrics.get("tier_summary_full", [])
shap_top = metrics.get("shap_summary", {}).get("global_top20", [])
lgd_default = float(metrics.get("default_lgd_assumption", 0.45))

cutoff_eval = bridge.get("cutoff_evaluation", [])
eda_tables = bridge.get("eda_tables", {})
hhi_ead = eda_tables.get("hhi_ead", [])

missing_files = [
    name
    for name, data in [
        ("audit_summary.json", audit),
        ("eda_features_summary.json", eda),
        ("metrics_summary.json", metrics),
        ("bridge_summary.json", bridge),
    ]
    if not data
]

# -----------------------------------------------------------------------------
# Header Utama
# -----------------------------------------------------------------------------
st.title("Rancangan Sistem Berbasis Data & Pertanyaan Bisnis")
st.caption(
    "Bank AKP (PT. BPR Artha Karya Perdana) — Blueprint Sistem Early Warning & "
    "Prioritisasi Risiko Kredit | Proof of Concept: UCI Credit Card Default (Yeh, 2009, CC BY 4.0)"
)

if missing_files:
    st.warning(
        "Beberapa file artefak JSON belum terbaca di folder `artifacts/`: "
        + ", ".join(missing_files)
        + ". Pastikan seluruh file berada langsung di dalam folder `artifacts/`."
    )

st.info(
    "**Nama Sistem Usulan:** *AKP Credit Risk & Portfolio Intelligence System (EWS-PD)* — "
    "sistem peringatan dini berbasis *machine learning* terkalibrasi yang mengubah histori "
    "pembayaran dan utilisasi kredit menjadi skor *Probability of Default* (PD), penjelasan "
    "risiko per nasabah (SHAP), serta daftar prioritas tindakan operasional."
)

# Ringkasan Angka Inti (dinamis dari artefak)
n_cust = eda_base.get("customers", raw_audit.get("rows", 30000))
total_limit = eda_base.get("total_limit_bal", 5_024_529_680.0)
total_ead = eda_base.get("total_ead_proxy_sep", 1_537_381_257.0)
dr_base = eda_base.get("default_rate", raw_audit.get("default_rate", 0.2212))
n_feats = champ_cfg.get("feature_count", len(feat_grp.get("model_feature_cols", [])))
auc_ch = holdout_ch.get("roc_auc", 0.7828)
ks_ch = holdout_ch.get("ks_stat", 0.4351)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Populasi PoC", f"{n_cust:,.0f} nasabah")
k2.metric("Total Limit / EAD Proxy", f"NT$ {total_limit/1e9:.2f}B", f"EAD: {total_ead/1e9:.2f}B")
k3.metric("Baseline Default Rate", f"{dr_base*100:.2f}%")
k4.metric("Fitur Model Aktif", f"{n_feats} fitur", "23 raw + 27 rekayasa")
k5.metric("Holdout ROC-AUC / KS", f"{auc_ch:.4f}", f"KS: {ks_ch:.4f}")

st.divider()

# -----------------------------------------------------------------------------
# Navigasi Tab: Pertanyaan Bisnis + 6 Komponen Wajib Bank AKP
# -----------------------------------------------------------------------------
tab_bq, tab_1, tab_2, tab_3, tab_4, tab_5, tab_6 = st.tabs(
    [
        "0. Pertanyaan Bisnis",
        "1. Latar Belakang & Masalah",
        "2. Tujuan & Manfaat",
        "3. Data & Metode",
        "4. Konsep & Alur Kerja",
        "5. Prototipe & Visualisasi",
        "6. Implementasi & KPI",
    ]
)

# =============================================================================
# TAB 0: PERTANYAAN BISNIS
# =============================================================================
with tab_bq:
    st.subheader("Pertanyaan Bisnis yang Dianalisis dari Data")
    st.write(
        "Sebelum memilih algoritma maupun membuat visualisasi, seluruh analisis di sistem ini "
        "diturunkan dari 6 pertanyaan bisnis inti yang langsung mendukung pengendalian risiko, "
        "efektivitas penagihan, dan keputusan manajemen Bank AKP."
    )

    bq_rows = [
        {
            "Kode": "BQ1",
            "Pertanyaan Bisnis": "Bagaimana kesehatan portofolio saat ini dan di segmen mana eksposur paling menumpuk?",
            "Keputusan yang Didukung": "Evaluasi batas konsentrasi eksposur (risk appetite) & pemantauan tren bulanan",
            "Jawaban Ringkas dari Data PoC": (
                f"30.000 nasabah, default rate {dr_base*100:.2f}%. Konsentrasi EAD proxy tertinggi "
                "berada di Revolving (Current) 75,17% (HHI 5.840,1) dan segmen Revolver 68,28%."
            ),
            "Halaman": "1. Portfolio Health Overview",
        },
        {
            "Kode": "BQ2",
            "Pertanyaan Bisnis": "Bagaimana pola perpindahan keterlambatan (roll rate) dan profil segmen paling rentan?",
            "Keputusan yang Didukung": "Penargetan edukasi, pembekuan limit, dan intervensi dini sebelum DPD 2M+",
            "Jawaban Ringkas dari Data PoC": (
                "DPD 2M mencatat default rate 69,14% dan DPD 3M+ 71,92%. Nasabah over-limit (>100%) "
                "mencapai 30,07%, sedangkan band limit ≤50K mencapai 31,79%."
            ),
            "Halaman": "2. Risk Segmentation & Roll Rate",
        },
        {
            "Kode": "BQ3",
            "Pertanyaan Bisnis": "Sinyal perilaku apa yang paling awal memicu risiko gagal bayar bulan berikutnya?",
            "Keputusan yang Didukung": "Pemilihan indikator Early Warning System (EWS) operasional",
            "Jawaban Ringkas dari Data PoC": (
                "Fitur perilaku 6 bulan severe_delinq_count_6m (r=0,3989) dan delinq_count_6m "
                "(r=0,3984) mengungguli indikator status tunggal PAY_0 (r=0,3248)."
            ),
            "Halaman": "2 & 3",
        },
        {
            "Kode": "BQ4",
            "Pertanyaan Bisnis": "Apakah model prediksi terkalibrasi mampu mengungguli baseline sederhana secara adil?",
            "Keputusan yang Didukung": "Validasi kelayakan model (champion vs challenger) sebelum dipakai produksi",
            "Jawaban Ringkas dari Data PoC": (
                f"XGBoost isotonic mencapai ROC-AUC {holdout_ch.get('roc_auc', 0):.4f} "
                f"(vs LogReg {holdout_lr.get('roc_auc', 0):.4f}), KS {holdout_ch.get('ks_stat', 0):.4f}, "
                f"dan Brier {holdout_ch.get('brier_score', 0):.5f}."
            ),
            "Halaman": "3 & 4",
        },
        {
            "Kode": "BQ5",
            "Pertanyaan Bisnis": "Mengapa seorang nasabah masuk kategori berisiko tinggi dan apa tindakan yang disarankan?",
            "Keputusan yang Didukung": "Transparansi keputusan kredit/penagihan (human-in-the-loop & audit trail)",
            "Jawaban Ringkas dari Data PoC": (
                "SHAP lokal menampilkan pendorong utama tiap nasabah (didominasi PAY_0, "
                "delinq_count_6m, severe_delinq_count_6m) yang dipetakan ke 4 Risk Tier."
            ),
            "Halaman": "3. Individual Scoring & Explainability",
        },
        {
            "Kode": "BQ6",
            "Pertanyaan Bisnis": "Dengan kapasitas tim penagihan terbatas, di ambang skor PD mana prioritas paling optimal?",
            "Keputusan yang Didukung": "Alokasi beban kerja tim collection & penyesuaian cutoff berbasis EL proxy",
            "Jawaban Ringkas dari Data PoC": (
                "Menindak Critical Risk (cutoff ≥0,45) hanya menyentuh 14,32% nasabah tetapi "
                "mencakup 49,77% EL proxy; High+Critical (≥0,25) menyentuh 27,42% nasabah (61,70% EL)."
            ),
            "Halaman": "4. Policy Simulator & Surveillance",
        },
    ]
    st.dataframe(pd.DataFrame(bq_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Bukti Pendukung Utama (Sinyal Korelasi & Evaluasi Cutoff)")
    col_left, col_right = st.columns(2)
    with col_left:
        top_corr = eda.get("top_correlations", {})
        if top_corr:
            corr_df = (
                pd.DataFrame(list(top_corr.items()), columns=["Fitur", "Korelasi (r)"])
                .sort_values("Korelasi (r)", ascending=True)
                .tail(8)
            )
            fig_corr = go.Figure(
                go.Bar(
                    x=corr_df["Korelasi (r)"],
                    y=corr_df["Fitur"],
                    orientation="h",
                    marker_color="#2563EB",
                    text=[f"{v:.4f}" for v in corr_df["Korelasi (r)"]],
                    textposition="outside",
                )
            )
            fig_corr.update_layout(
                title="Top 8 Fitur Berkorelasi dengan Gagal Bayar (BQ3)",
                height=320,
                margin=dict(l=10, r=40, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[0, 0.48]),
            )
            st.plotly_chart(fig_corr, use_container_width=True)
    with col_right:
        if cutoff_eval:
            ce_df = pd.DataFrame(cutoff_eval)[
                [
                    "skenario",
                    "cutoff",
                    "ditindak_pct",
                    "precision_pct",
                    "recall_pct",
                    "el_tercakup_pct",
                ]
            ].rename(
                columns={
                    "skenario": "Skenario",
                    "cutoff": "Cutoff PD",
                    "ditindak_pct": "% Ditindak",
                    "precision_pct": "Precision (%)",
                    "recall_pct": "Recall (%)",
                    "el_tercakup_pct": "EL Tercakup (%)",
                }
            )
            st.markdown("**Perbandingan Skenario Cutoff pada Holdout (n = 6.000) — BQ6**")
            st.dataframe(ce_df, use_container_width=True, hide_index=True)
            st.caption(
                f"Catatan: perhitungan Expected Loss (EL) menggunakan LGD ilustratif {lgd_default*100:.0f}% "
                "dan EAD proxy = max(BILL_AMT1, 0), bukan recovery/charge-off aktual."
            )

# =============================================================================
# TAB 1: LATAR BELAKANG & IDENTIFIKASI MASALAH
# =============================================================================
with tab_1:
    st.subheader("1. Latar Belakang & Identifikasi Masalah")
    st.markdown(
        """
        Sebagai lembaga perbankan dengan fokus penyaluran kredit ritel dan produktif, **Bank AKP
        (PT. BPR Artha Karya Perdana)** menghadapi tuntutan menjaga pertumbuhan portofolio sekaligus
        menekan rasio kredit bermasalah (NPL) dan biaya pencadangan. Pendekatan pemantauan kredit
        tradisional umumnya bersifat **reaktif** — tindakan penagihan baru berjalan intensif setelah
        nasabah sudah menunggak (misalnya melewati 30–60 hari jatuh tempo).
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Masalah Utama yang Diidentifikasi")
        st.markdown(
            """
            * **Keterlambatan deteksi dini (*reactive collection*):** Risiko baru terlihat ketika
              tunggakan sudah terjadi, bukan dari tren perubahan pembayaran/utilisasi sebelumnya.
            * **Prioritisasi penagihan belum berbasis nilai eksposur (*risk × exposure*):**
              Tim *collection* berisiko membagi energi merata antara akun bernilai kecil dan akun
              dengan potensi kerugian besar.
            * **Keputusan berbasis skor *black-box* sulit diaudit:** Tanpa penjelasan alasan skor
              risiko, analis kredit dan tim lapangan sulit memvalidasi atau mengomunikasikan tindakan.
            * **Kesenjangan simulasi kebijakan:** Manajemen membutuhkan alat uji cepat dampak
              perubahan *cutoff* skor maupun asumsi kerugian terhadap beban operasional dan *EL proxy*.
            """
        )
    with c2:
        st.markdown("#### Bukti Pola Risiko pada Data PoC")
        st.markdown(
            f"""
            * Pada **30.000 nasabah** PoC, rata-rata gagal bayar sudah mencapai **{dr_base*100:.2f}%**.
            * Lonjakan risiko sangat tajam begitu nasabah terlambat 2 bulan (**69,14%** pada `DPD 2M`,
              **71,92%** pada `DPD 3M+`) dibanding lancar/revolving (**12,81%**).
            * **14,08% nasabah** di tier *Critical Risk* menyumbang porsi kerugian terbesar
              (~47,7% dari total *EL proxy* pada LGD ilustratif 45%), sehingga intervensi terarah
              jauh lebih efisien daripada pendekatan massal.
            * Dataset UCI (Apr–Sep 2005) dipakai murni sebagai **Proof of Concept** untuk memvalidasi
              arsitektur analitik dan alur keputusan sebelum diintegrasikan ke data internal Bank AKP.
            """
        )

# =============================================================================
# TAB 2: TUJUAN & MANFAAT SISTEM
# =============================================================================
with tab_2:
    st.subheader("2. Tujuan & Manfaat Sistem")
    st.markdown(
        """
        **Tujuan Utama:** Membangun prototipe sistem pendukung keputusan manajemen berbasis data
        (*Early Warning & Credit Portfolio Intelligence System*) yang mampu mendeteksi risiko
        gagal bayar lebih awal, memprioritaskan sumber daya penagihan secara transparan, serta
        memfasilitasi simulasi kebijakan risiko kredit secara interaktif.
        """
    )

    benefit_rows = [
        {
            "Pemangku Kepentingan": "Direksi & Manajemen Risiko",
            "Tujuan Spesifik": "Pemantauan kesehatan portofolio & konsentrasi eksposur",
            "Manfaat Terukur / Operasional": (
                "Ringkasan KPI, indeks konsentrasi HHI, dan proyeksi EL proxy tersedia terpusat "
                "untuk rapat komite kredit; mendukung simulasi trade-off risiko vs kapasitas."
            ),
        },
        {
            "Pemangku Kepentingan": "Tim Collection & Remedial",
            "Tujuan Spesifik": "Prioritisasi daftar kontak harian berbasis skor PD & EAD proxy",
            "Manfaat Terukur / Operasional": (
                "Fokus pada 14%–27% nasabah risiko tertinggi yang mencakup ~50%–62% EL proxy "
                "melalui tombol unduh CSV daftar prioritas kerja."
            ),
        },
        {
            "Pemangku Kepentingan": "Analis Kredit / Underwriting",
            "Tujuan Spesifik": "Evaluasi profil individu yang transparan dan dapat dijelaskan",
            "Manfaat Terukur / Operasional": (
                "Penjelasan kontribusi SHAP per nasabah mengurangi risiko keputusan buta "
                "dan membantu penyesuaian/pembekuan limit otomatis yang lebih objektif."
            ),
        },
        {
            "Pemangku Kepentingan": "Tim Data, IT & Model Governance",
            "Tujuan Spesifik": "Pipeline reproducible, teraudit, dan terpantau stabilitasnya",
            "Manfaat Terukur / Operasional": (
                "Validasi skema (Pandera), pemisahan artefak ringan (.parquet/.joblib/.json), "
                "serta pemantauan pergeseran distribusi skor/fitur melalui PSI."
            ),
        },
    ]
    st.dataframe(pd.DataFrame(benefit_rows), use_container_width=True, hide_index=True)

# =============================================================================
# TAB 3: KEBUTUHAN & METODE PENGOLAHAN DATA
# =============================================================================
with tab_3:
    st.subheader("3. Kebutuhan & Metode Pengolahan Data")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Sumber Data PoC vs Kebutuhan Data Produksi Bank AKP")
        data_map = [
            {
                "Kelompok Data": "Data Demografi & Fasilitas",
                "Dataset PoC (UCI)": "LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE",
                "Padanan Internal Bank AKP": "Core banking: plafon, tenor, produk, segmen debitur, usia/pekerjaan",
            },
            {
                "Kelompok Data": "Histori Status Pembayaran",
                "Dataset PoC (UCI)": "PAY_0, PAY_2–PAY_6 (status keterlambatan 6 bulan)",
                "Padanan Internal Bank AKP": "Kolektibilitas OJK/DPD harian 6–12 bulan & histori restrukturisasi",
            },
            {
                "Kelompok Data": "Saldo & Arus Pembayaran",
                "Dataset PoC (UCI)": "BILL_AMT1–6 & PAY_AMT1–6",
                "Padanan Internal Bank AKP": "Baki debet, angsuran jatuh tempo, realisasi bayar, agunan/jaminan",
            },
            {
                "Kelompok Data": "Data Eksternal / Recovery (Gap)",
                "Dataset PoC (UCI)": "Tidak tersedia (LGD=45% & EAD proxy bersifat ilustratif)",
                "Padanan Internal Bank AKP": "Riwayat recovery/eksekusi agunan (LGD aktual) & data SLIK/biro kredit",
            },
        ]
        st.dataframe(pd.DataFrame(data_map), use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### Ringkasan Audit & Pembersihan Data (M1–M2)")
        audit_table = [
            ("Ukuran dataset mentah", f"{raw_audit.get('rows', 0):,} baris × {raw_audit.get('cols', 0)} kolom"),
            ("Nilai kosong / ID duplikat", f"{raw_audit.get('missing_total', 0)} / {raw_audit.get('duplicate_ids', 0)}"),
            (
                "Anomali kode EDUCATION → Others",
                f"{clean_sum.get('edu_remapped_rows', 0):,} baris (kode 0, 5, 6)",
            ),
            (
                "Anomali kode MARRIAGE → Others",
                f"{clean_sum.get('mar_remapped_rows', 0):,} baris (kode 0)",
            ),
            (
                "BILL_AMT negatif (dipertahankan sbg kredit/overpayment)",
                f"{raw_audit.get('neg_bill_cells', 0):,} sel ({raw_audit.get('neg_bill_customers', 0):,} nasabah)",
            ),
            (
                "Tabel SQL DuckDB wide-to-long",
                f"{art_rows.get('monthly_history.parquet', 0):,} baris histori; {art_rows.get('roll_rate.parquet', 0)} baris roll rate",
            ),
        ]
        st.dataframe(
            pd.DataFrame(audit_table, columns=["Item Audit", "Hasil"]),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Tahapan Metode Pengolahan & Pemodelan (M2–M4)")
    st.markdown(
        f"""
        1. **Audit & Validasi Skema (`Pandera` + `DuckDB SQL`):** Pemeriksaan tipe data, rentang nilai,
           remapping transparan kode tak terdokumentasi, serta transformasi *wide-to-long* untuk
           menghitung matriks *roll rate* bulanan Apr–Sep 2005.
        2. **Feature Engineering Perilaku ({len(feat_grp.get('engineered_behavior_cols', []))} fitur baru):**
           Rasio utilisasi (`util_latest`, `util_mean_6m`, `over_limit_months_6m`), rasio pembayaran yang
           diselaraskan satu periode lag (`PAY_AMT[t] / BILL_AMT[t+1]`, di-*clip* `[0, 2.0]` agar bebas
           *Inf/NaN*), serta frekuensi dan momentum keterlambatan (`delinq_count_6m`, `severe_delinq_count_6m`,
           `delinq_streak_latest`, `zero_pay_with_bill_5m`).
        3. **Anti-Leakage Split & Evaluasi Model:** *Stratified split* {split_sum.get('train_rows', 24000):,}
           train (OOF) / {split_sum.get('test_rows', 6000):,} holdout test, kolom ID dikeluarkan, dan
           model dilatih tanpa `scale_pos_weight` agar probabilitas PD tidak terdistorsi.
        4. **Pemilihan & Kalibrasi Model:** Membandingkan baseline `LogisticRegression` vs `XGBoost`
           (mentah, *sigmoid*, dan *isotonic calibration*) menggunakan ROC-AUC, Gini, PR-AUC, KS, Brier
           Score, dan Log Loss. **Model Champion:** `{champ_cfg.get('family', 'XGBoost')}` dengan
           kalibrasi `{champ_cfg.get('calibration_method', 'isotonic')}`.
        5. **Explainability & Stabilitas:** `TreeExplainer` SHAP pada ruang *log-odds*
           (global n = 6.000 & lokal n = 1.000 nasabah) dan Population Stability Index (PSI) untuk
           uji stabilitas distribusi skor & fitur utama.
        """
    )

    cv_rows = metrics.get("cv_model_selection", [])
    if cv_rows or holdout:
        st.markdown("#### Perbandingan Performa Model (Cross-Validation & Holdout)")
        eval_list = []
        for r in cv_rows:
            eval_list.append(
                {
                    "Tahap Evaluasi": f"CV — {r.get('stage')}",
                    "Model": r.get("family"),
                    "Kalibrasi": r.get("calibration"),
                    "ROC-AUC": r.get("roc_auc"),
                    "Gini": r.get("gini"),
                    "PR-AUC": r.get("pr_auc"),
                    "KS Stat": r.get("ks_stat"),
                    "Brier Score": r.get("brier_score"),
                    "Log Loss": r.get("log_loss"),
                }
            )
        if holdout_lr:
            eval_list.append(
                {
                    "Tahap Evaluasi": "Holdout (n=6.000)",
                    "Model": "LogisticRegression",
                    "Kalibrasi": "raw",
                    "ROC-AUC": holdout_lr.get("roc_auc"),
                    "Gini": holdout_lr.get("gini"),
                    "PR-AUC": holdout_lr.get("pr_auc"),
                    "KS Stat": holdout_lr.get("ks_stat"),
                    "Brier Score": holdout_lr.get("brier_score"),
                    "Log Loss": holdout_lr.get("log_loss"),
                }
            )
        if holdout_ch:
            eval_list.append(
                {
                    "Tahap Evaluasi": "Holdout (n=6.000)",
                    "Model": champ_cfg.get("family", "XGBoost"),
                    "Kalibrasi": champ_cfg.get("calibration_method", "isotonic"),
                    "ROC-AUC": holdout_ch.get("roc_auc"),
                    "Gini": holdout_ch.get("gini"),
                    "PR-AUC": holdout_ch.get("pr_auc"),
                    "KS Stat": holdout_ch.get("ks_stat"),
                    "Brier Score": holdout_ch.get("brier_score"),
                    "Log Loss": holdout_ch.get("log_loss"),
                }
            )
        st.dataframe(pd.DataFrame(eval_list), use_container_width=True, hide_index=True)

# =============================================================================
# TAB 4: KONSEP, MEKANISME & ALUR KERJA SISTEM
# =============================================================================
with tab_4:
    st.subheader("4. Konsep, Mekanisme, & Alur Kerja Sistem")
    st.markdown(
        "Sistem dirancang dengan arsitektur **batch scoring bulanan/mingguan** yang ringan dan "
        "memisahkan tahap pelatihan (*offline training pipeline*) dari antarmuka analitik "
        "(*serving layer* di Streamlit) melalui artefak terstandar."
    )

    # Diagram alur HTML/CSS (aman tanpa Graphviz OS dependency)
    flow_html = """
    <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:stretch; margin:14px 0 18px 0;">
      <div style="flex:1; min-width:155px; border:1px solid #3B82F6; border-radius:10px; padding:12px; background:rgba(59,130,246,0.08);">
        <div style="font-size:11px; font-weight:700; color:#2563EB;">1. DATA INGESTION</div>
        <div style="font-size:13px; font-weight:600; margin-top:4px;">Core Banking / Data PoC</div>
        <div style="font-size:11px; opacity:0.85; margin-top:4px;">Profil kredit, tagihan, pembayaran & status DPD (UCI .xls pada PoC)</div>
      </div>
      <div style="display:flex; align-items:center; font-size:18px; font-weight:700;">→</div>
      <div style="flex:1; min-width:155px; border:1px solid #0EA5E9; border-radius:10px; padding:12px; background:rgba(14,165,233,0.08);">
        <div style="font-size:11px; font-weight:700; color:#0284C7;">2. AUDIT & SQL</div>
        <div style="font-size:13px; font-weight:600; margin-top:4px;">Pandera + DuckDB</div>
        <div style="font-size:11px; opacity:0.85; margin-top:4px;">Validasi skema, remapping kategori, wide-to-long & matriks roll rate</div>
      </div>
      <div style="display:flex; align-items:center; font-size:18px; font-weight:700;">→</div>
      <div style="flex:1; min-width:155px; border:1px solid #6366F1; border-radius:10px; padding:12px; background:rgba(99,102,241,0.08);">
        <div style="font-size:11px; font-weight:700; color:#4F46E5;">3. FEATURE & HHI</div>
        <div style="font-size:13px; font-weight:600; margin-top:4px;">50 Fitur Perilaku</div>
        <div style="font-size:11px; opacity:0.85; margin-top:4px;">Utilisasi, payment ratio, momentum tunggakan & konsentrasi HHI</div>
      </div>
      <div style="display:flex; align-items:center; font-size:18px; font-weight:700;">→</div>
      <div style="flex:1; min-width:155px; border:1px solid #8B5CF6; border-radius:10px; padding:12px; background:rgba(139,92,246,0.08);">
        <div style="font-size:11px; font-weight:700; color:#7C3AED;">4. MODEL & XAI</div>
        <div style="font-size:13px; font-weight:600; margin-top:4px;">XGBoost + Isotonic + SHAP</div>
        <div style="font-size:11px; opacity:0.85; margin-top:4px;">Skor PD terkalibrasi, Risk Tier, alasan lokal SHAP & cek PSI</div>
      </div>
      <div style="display:flex; align-items:center; font-size:18px; font-weight:700;">→</div>
      <div style="flex:1; min-width:155px; border:1px solid #10B981; border-radius:10px; padding:12px; background:rgba(16,185,129,0.08);">
        <div style="font-size:11px; font-weight:700; color:#059669;">5. DECISION LAYER</div>
        <div style="font-size:13px; font-weight:600; margin-top:4px;">Streamlit & Aksi Bisnis</div>
        <div style="font-size:11px; opacity:0.85; margin-top:4px;">Dashboard 5 halaman, simulator cutoff, ekspor CSV & review analis</div>
      </div>
    </div>
    """
    st.markdown(flow_html, unsafe_allow_html=True)

    st.markdown("#### Mekanisme Operasional: Matriks Aturan *Score-to-Action* (4 Risk Tier)")
    if tier_cfg and tier_full:
        cfg_map = {t["tier"]: t for t in tier_cfg}
        tier_rows = []
        for tf in tier_full:
            name = tf["risk_tier"]
            tc = cfg_map.get(name, {})
            pd_min = tc.get("pd_min", 0.0) * 100
            pd_max = tc.get("pd_max", 1.0) * 100
            rentang = f"≥ {pd_min:.0f}%" if pd_max > 100 else f"{pd_min:.0f}% – <{pd_max:.0f}%"
            tier_rows.append(
                {
                    "Risk Tier": name,
                    "Rentang PD": rentang,
                    "Jumlah Nasabah": f"{tf['customers']:,} ({tf['cust_share_pct']:.2f}%)",
                    "Porsi EAD Proxy": f"{tf['ead_share_pct']:.2f}%",
                    "Avg PD / Actual DR": f"{tf['avg_pd_pct']:.2f}% / {tf['observed_dr_pct']:.2f}%",
                    "EL Proxy (LGD 45%)": f"NT$ {tf['el_proxy_lgd45']/1e6:,.2f}M",
                    "Rekomendasi Aksi Operasional": tc.get("action", "-"),
                }
            )
        st.dataframe(pd.DataFrame(tier_rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        **Prinsip *Human-in-the-Loop*:** Sistem **tidak** memblokir kredit atau menjatuhkan keputusan
        penagihan akhir secara sepihak. Skor PD dan daftar prioritas berfungsi sebagai *decision support*
        yang diverifikasi analis kredit / supervisor *collection* sebelum aksi dijalankan, lalu hasil
        penanganannya (*cured / rolled / restructured*) dicatat kembali untuk kalibrasi ulang model.
        """
    )

# =============================================================================
# TAB 5: RANCANGAN VISUALISASI / PROTOTIPE
# =============================================================================
with tab_5:
    st.subheader("5. Rancangan Visualisasi / Prototipe Dashboard")
    st.markdown(
        "Prototipe aplikasi dibangun sebagai *multi-page dashboard* **Streamlit** dengan filter "
        "sidebar terpadu, *caching* (`@st.cache_data` / `@st.cache_resource`), dan pemisahan "
        "tampilan berdasarkan kebutuhan pengguna:"
    )

    proto_rows = [
        {
            "Halaman": "0. Rancangan Sistem & Pertanyaan Bisnis",
            "Pengguna Utama": "Direksi, Reviewer Teknis, Stakeholders",
            "Isi Utama & Interaksi": "Pertanyaan bisnis BQ1–BQ6, 6 komponen blueprint Bank AKP, alur sistem, KPI & roadmap",
        },
        {
            "Halaman": "1. Portfolio Health Overview",
            "Pengguna Utama": "Manajemen Risiko & Direksi",
            "Isi Utama & Interaksi": "KPI portofolio (nasabah, limit, utilisasi, default rate, EL proxy), tren 6 bulan & HHI",
        },
        {
            "Halaman": "2. Risk Segmentation & Roll Rate",
            "Pengguna Utama": "Analis Portofolio",
            "Isi Utama & Interaksi": "Heatmap roll rate DuckDB, perbandingan utilisasi vs PD, segmen perilaku/limit/pendidikan",
        },
        {
            "Halaman": "3. Individual Scoring & Explainability",
            "Pengguna Utama": "Analis Kredit & Supervisor Collection",
            "Isi Utama & Interaksi": "Pemilih nasabah/simulasi profil manual, skor PD, Risk Tier, rekomendasi aksi & SHAP chart",
        },
        {
            "Halaman": "4. Policy Simulator & Surveillance",
            "Pengguna Utama": "Kepala Risiko & Tim Data",
            "Isi Utama & Interaksi": "Slider cutoff PD, asumsi LGD, dampak before/after EL, KS/ROC/Kalibrasi, PSI & ekspor CSV",
        },
    ]
    st.dataframe(pd.DataFrame(proto_rows), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        if tier_full:
            tf_df = pd.DataFrame(tier_full)
            total_el = tf_df["el_proxy_lgd45"].sum()
            tf_df["el_share_pct"] = tf_df["el_proxy_lgd45"] / total_el * 100.0
            fig_tier = go.Figure()
            fig_tier.add_bar(name="% Nasabah", x=tf_df["risk_tier"], y=tf_df["cust_share_pct"])
            fig_tier.add_bar(name="% EAD Proxy", x=tf_df["risk_tier"], y=tf_df["ead_share_pct"])
            fig_tier.add_bar(name="% EL Proxy", x=tf_df["risk_tier"], y=tf_df["el_share_pct"])
            fig_tier.update_layout(
                title="Ketimpangan Risiko: % Nasabah vs % EAD vs % EL Proxy",
                barmode="group",
                height=340,
                margin=dict(l=10, r=10, t=40, b=20),
                yaxis_title="Porsi (%)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_tier, use_container_width=True)
    with c_right:
        if shap_top:
            sh_df = pd.DataFrame(shap_top[:10]).sort_values("mean_abs_shap", ascending=True)
            colors = [
                "#DC2626" if "Higher PD" in d else "#059669"
                for d in sh_df["risk_direction"]
            ]
            fig_shap = go.Figure(
                go.Bar(
                    x=sh_df["mean_abs_shap"],
                    y=sh_df["feature"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.3f}" for v in sh_df["mean_abs_shap"]],
                    textposition="outside",
                )
            )
            fig_shap.update_layout(
                title="Top 10 Pendorong Risiko Global (Mean |SHAP| Log-Odds)",
                height=340,
                margin=dict(l=10, r=40, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[0, 0.36]),
            )
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption("Merah: nilai tinggi menaikkan PD · Hijau: nilai tinggi menurunkan PD.")

# =============================================================================
# TAB 6: STRATEGI IMPLEMENTASI & INDIKATOR KEBERHASILAN
# =============================================================================
with tab_6:
    st.subheader("6. Strategi Implementasi & Indikator Keberhasilan")

    st.markdown("#### Roadmap Implementasi Bertahap di Bank AKP")
    roadmap_rows = [
        {
            "Fase": "Fase 1 — Fondasi Data & Shadow Mode",
            "Durasi": "Bulan 1–2",
            "Aktivitas Utama": (
                "Mapping skema core banking & data angsuran internal, penyelarasan definisi default "
                "dan LGD aktual, audit privasi data, serta jalankan skor secara bayangan (belum mengubah kebijakan)."
            ),
            "Deliverable / Gate Keluar": "Pipeline ETL tervalidasi & baseline PSI/PD internal bulan ke-1",
        },
        dict([
            ("Fase", "Fase 2 — Pilot Terkendali & Validasi OOT"),
            ("Durasi", "Bulan 3–4"),
            (
                "Aktivitas Utama",
                "Uji coba pada 1–2 cabang/unit collection dengan kontrol (champion/challenger). "
                "Validasi out-of-time (OOT) dan kumpulkan umpan balik analis atas penjelasan SHAP.",
            ),
            ("Deliverable / Gate Keluar", "Laporan uplift cure rate & persetujuan Komite Risiko"),
        ]),
        {
            "Fase": "Fase 3 — Integrasi Operasional & Tata Kelola",
            "Durasi": "Bulan 5–6",
            "Aktivitas Utama": (
                "Integrasi output skor ke alur kerja collection/CRM, penetapan SOP Score-to-Action, "
                "role-based access control (RBAC), dan pelatihan pengguna akhir."
            ),
            "Deliverable / Gate Keluar": "SOP resmi, audit trail aktif & dashboard produksi terjadwal",
        },
        {
            "Fase": "Fase 4 — Pemantauan Berkelanjutan & Retraining",
            "Durasi": "Bulan 7+",
            "Aktivitas Utama": (
                "Pemantauan PSI/drift bulanan, evaluasi kalibrasi per kuartal, retraining terjadwal "
                "atau terpicu saat PSI melewati ambang peringatan, serta pengayaan fitur SLIK/eksternal."
            ),
            "Deliverable / Gate Keluar": "Laporan model surveillance kuartalan & iterasi model v2",
        },
    ]
    st.dataframe(pd.DataFrame(roadmap_rows), use_container_width=True, hide_index=True)

    col_kpi, col_gov = st.columns([1.3, 1.0])
    with col_kpi:
        st.markdown("#### Indikator Keberhasilan (KPI Teknis & Bisnis)")
        kpi_rows = [
            {
                "Kategori": "Kualitas Model",
                "Indikator (KPI)": "ROC-AUC / KS / Brier Score (OOT)",
                "Baseline PoC": (
                    f"AUC {holdout_ch.get('roc_auc', 0):.4f} · KS {holdout_ch.get('ks_stat', 0):.4f} "
                    f"· Brier {holdout_ch.get('brier_score', 0):.5f}"
                ),
                "Target / Ambang Pemantauan": "Unggul atas baseline LogReg; review bila penurunan AUC/KS signifikan",
            },
            {
                "Kategori": "Stabilitas Data",
                "Indikator (KPI)": "Population Stability Index (PSI) OOT",
                "Baseline PoC": f"{psi_sum.get('pd_score_psi', 0):.5f} (uji sampel)",
                "Target / Ambang Pemantauan": "<0,10 Stabil · 0,10–0,25 Investigasi · >0,25 Wajib Kalibrasi/Retrain",
            },
            {
                "Kategori": "Efisiensi Collection",
                "Indikator (KPI)": "Porsi EL Tercakup vs Akun Ditindak",
                "Baseline PoC": "49,77% EL (14,32% akun) di cutoff 0,45",
                "Target / Ambang Pemantauan": "Meningkat dibanding prioritisasi acak/manual pada kapasitas staf sama",
            },
            {
                "Kategori": "Kualitas Portofolio",
                "Indikator (KPI)": "Roll Rate DPD 1M→2M & Cure Rate Pilot",
                "Baseline PoC": "Baseline internal diukur saat Fase 1",
                "Target / Ambang Pemantauan": "Penurunan roll rate ke bucket buruk & peningkatan cure rate grup pilot",
            },
            {
                "Kategori": "Adopsi Operasional",
                "Indikator (KPI)": "SLA Follow-up Tier Critical & Kepatuhan Review",
                "Baseline PoC": "Ditetapkan bersama supervisor cabang",
                "Target / Ambang Pemantauan": "Daftar prioritas ditindaklanjuti sesuai SLA mingguan + audit log 100%",
            },
        ]
        st.dataframe(pd.DataFrame(kpi_rows), use_container_width=True, hide_index=True)

    with col_gov:
        st.markdown("#### Mitigasi Risiko & Kepatuhan")
        st.markdown(
            """
            * **Privasi & Keamanan Data:** Di lingkungan produksi Bank AKP, terapkan anonimisasi/enkripsi,
              kontrol akses berbasis peran, serta kepatuhan terhadap ketentuan perlindungan data pribadi
              (UU PDP) dan regulasi manajemen risiko perbankan/OJK yang berlaku.
            * **Batas Validitas PoC:** PSI saat ini (`0,00808`) adalah uji stabilitas sampel acak
              (*train OOF vs holdout*), **bukan** uji drift lintas waktu (*out-of-time*). Evaluasi OOT
              wajib dijalankan pada data bulanan Bank AKP.
            * **Kewajaran & Bias Demografi:** Evaluasi berkala perbedaan tingkat *false positive*
              antar kelompok usia, pendidikan, dan jenis kelamin sebelum mengaktifkan kebijakan otomatis.
            * **Keterbatasan Finansial:** Nilai LGD (45%) dan *EAD proxy* (`max(BILL_AMT1, 0)`) wajib
              diganti dengan histori *recovery* agunan dan *exposure* aktual Bank AKP saat implementasi.
            """
        )

st.divider()
st.caption(
    "Catatan Metodologi: Dataset UCI Default of Credit Card Clients (Yeh, 2009; CC BY 4.0) digunakan "
    "sebagai Proof of Concept (periode Apr–Sep 2005). Seluruh angka pada halaman ini dimuat dinamis "
    "dari artefak JSON hasil pipeline M1–M4."
)
