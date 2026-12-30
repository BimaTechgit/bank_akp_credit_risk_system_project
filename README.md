# AKP Credit Risk & Portfolio Intelligence System (EWS-PD)

**Proof of Concept (PoC) Sistem Peringatan Dini, Pemodelan *Probability of Default* (PD), Explainability (SHAP), dan Simulator Kebijakan Penagihan untuk PT. BPR Artha Karya Perdana (Bank AKP).**

[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20Isotonic-1F6FEB)](https://xgboost.readthedocs.io/)

> **Catatan Data:** Proyek ini menggunakan dataset publik **UCI Default of Credit Card Clients** (Yeh, 2009 — CC BY 4.0, periode Apr–Sep 2005, 30.000 nasabah) murni sebagai *Proof of Concept* untuk memvalidasi arsitektur analitik, alur pemodelan, dan antarmuka pengambilan keputusan sebelum diterapkan pada data internal Bank AKP.

---

## Ringkasan Utama Proyek

| Metrik / Komponen | Nilai / Hasil |
| :--- | :--- |
| **Populasi Data PoC** | 30.000 nasabah (24.000 *train OOF* / 6.000 *holdout test*) |
| **Total Limit / *EAD Proxy*** | NT\$ 5,02 miliar / NT\$ 1,54 miliar |
| **Baseline *Default Rate*** | 22,12% |
| **Jumlah Fitur Model** | 50 fitur (3 kategorikal, 20 numerik mentah, 27 fitur perilaku rekayasa) |
| **Model *Champion*** | **XGBoost + *Isotonic Calibration*** |
| **Performa *Holdout* (n = 6.000)** | **ROC-AUC 0,7828** · **KS 0,4351** · **PR-AUC 0,5656** · **Brier 0,13395** |
| **Baseline Pembanding** | Logistic Regression (ROC-AUC 0,7638 · KS 0,3959 · Brier 0,13829) |
| **Uji Stabilitas (PSI)** | `0,00808` (uji sampel *train* vs *holdout*; uji *out-of-time* wajib di produksi) |
| **Efisiensi *Cutoff* PD ≥ 0,45** | Menindak **14,32%** nasabah, mencakup **49,77% *EL proxy*** |

---

## Pertanyaan Bisnis Utama (BQ1–BQ6)

1. **BQ1 (Kesehatan & Konsentrasi Portofolio):** Di segmen mana eksposur menumpuk? (`Revolving Current` menguasai 75,17% *EAD proxy*, HHI 5.840,1).
2. **BQ2 (*Roll Rate* & Segmen Rentan):** Seberapa tajam kenaikan risiko keterlambatan? (`DPD 2M` = 69,14% dan `DPD 3M+` = 71,92% vs lancar 12,81%; *over-limit* >100% = 30,07%).
3. **BQ3 (Sinyal Dini Perilaku):** Fitur apa yang paling memprediksi gagal bayar? (`severe_delinq_count_6m` r = 0,3989 dan `delinq_count_6m` r = 0,3984 mengungguli status tunggal `PAY_0` r = 0,3248).
4. **BQ4 (Akurasi & Kalibrasi Model):** Apakah model terkalibrasi unggul dari baseline sederhana? (Ya, unggul di seluruh metrik diskriminasi & kalibrasi).
5. **BQ5 (Transparansi & *Explainability*):** Mengapa seorang nasabah mendapat skor PD tinggi? (Dijelaskan per nasabah lewat `SHAP` *log-odds* di Halaman 3).
6. **BQ6 (Optimasi Kapasitas Penagihan):** Di *cutoff* skor mana alokasi tim *collection* paling efisien? (Disimulasikan interaktif lewat 4 *slider* di Halaman 4).

---

## Struktur Repositori

```text
bank-akp-credit-risk-system/
├── .streamlit/
│   └── config.toml                                 # Tema warna & konfigurasi Streamlit
├── artifacts/                                      # Artefak hasil pipeline M1–M4 (.parquet, .json, .joblib)
│   ├── scored_portfolio.parquet
│   ├── shap_data.parquet                           # Format long (13.000 x 13)
│   ├── roll_rate.parquet
│   ├── hhi_concentration.parquet
│   ├── monthly_history.parquet
│   ├── model_pipeline.joblib                       # Dict berisi 'calibrated_pipeline'
│   ├── metrics_summary.json
│   ├── bridge_summary.json
│   ├── eda_features_summary.json
│   └── audit_summary.json
├── pages/
│   ├── 0_Rancangan_Sistem_dan_Pertanyaan_Bisnis.py # Blueprint 6 poin & BQ1–BQ6
│   ├── 1_Portfolio_Health_Overview.py              # KPI, tren 6 bulan, & HHI
│   ├── 2_Risk_Segmentation_and_Roll_Rate.py        # Heatmap roll rate & segmen risiko
│   ├── 3_Individual_Scoring_and_Explainability.py  # SHAP lokal & simulasi What-If
│   └── 4_Policy_Simulator_and_Surveillance.py      # 4 slider kebijakan, Confusion Matrix, PSI & CSV
├── notebooks/                                      # Notebook pipeline M1–M4 (Colab)
├── app.py                                          # Beranda & titik masuk Streamlit
├── utils.py                                        # Loader ber-cache, extract_predictor & 27 fitur perilaku
├── requirements.txt
├── README.md
└── RANCANGAN_SISTEM.md
```

---

## Cara Menjalankan Dashboard Secara Lokal

```bash
# 1. Clone atau ekstrak repositori
git clone https://github.com/BimaTechgit/bank-akp-credit-risk-system.git
cd bank-akp-credit-risk-system

# 2. (Disarankan) Buat & aktifkan virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependensi
python -m pip install -r requirements.txt

# 4. Jalankan dashboard
streamlit run app.py
```

Aplikasi akan terbuka otomatis di `http://localhost:8501`.

---

## Fitur Utama Dashboard (Multi-Page)

* **Halaman 0 — Rancangan Sistem & Pertanyaan Bisnis:** Merangkum BQ1–BQ6 serta keenam komponen wajib rancangan sistem Bank AKP secara interaktif.
* **Halaman 1 — Portfolio Health Overview:** KPI kesehatan portofolio, distribusi *risk tier*, tren 6 bulan, dan indeks konsentrasi HHI.
* **Halaman 2 — Risk Segmentation & Roll Rate:** *Heatmap* perpindahan status pembayaran (`Roll Rate`), analisis utilisasi vs PD, dan profil segmen rentan.
* **Halaman 3 — Individual Scoring & Explainability:** Pencarian skor nasabah, grafik kontribusi **SHAP lokal**, serta tab **Simulasi Profil Baru (*What-If*)** menggunakan `calibrated_pipeline`.
* **Halaman 4 — Policy Simulator & Surveillance:** Dilengkapi 4 *slider* interaktif untuk manajemen Bank AKP (`Ambang Cutoff PD`, `Asumsi LGD`, `Mitigasi EAD`, dan `Turun PD via Outreach`), tombol *preset* (`0,50`, `0,2734 KS Optimal`, `0,45`, `0,25`), *Confusion Matrix* dinamis, kurva ROC/PR, pemantauan PSI, dan unduh CSV daftar prioritas *early collection*.

---

## Lisensi & Atribusi

* **Dataset:** Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* UCI Machine Learning Repository (CC BY 4.0).
* **Penulis:** Bimasakti Faturrahman Soetedjo · [GitHub](https://github.com/BimaTechgit/bank_akp_credit_risk_system_project.git)
