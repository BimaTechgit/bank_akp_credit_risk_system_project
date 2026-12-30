# Rancangan Sistem Berbasis Data

## AKP Credit Risk & Portfolio Intelligence System (EWS-PD)

**Institusi Target:** PT. BPR Artha Karya Perdana (Bank AKP)\
**Penyusun:** Bimasakti Faturrahman Soetedjo\
**Status Dokumen:** *Proof of Concept* (PoC) — Siap Tinjau Manajemen & Rekrutmen\
**Dataset PoC:** UCI *Default of Credit Card Clients* (Yeh, 2009 — CC BY 4.0; 30.000 nasabah, periode Apr–Sep 2005)

---

## 1. Latar Belakang & Identifikasi Masalah

Bank AKP (PT. BPR Artha Karya Perdana) perlu menjaga pertumbuhan penyaluran kredit ritel dan produktif secara sehat sekaligus menekan risiko kredit bermasalah (*Non-Performing Loan* / NPL) dan biaya pencadangan. Pendekatan pemantauan kredit konvensional umumnya bersifat **reaktif**—penagihan intensif baru berjalan setelah nasabah sudah menunggak 30–60 hari atau lebih.

### Masalah Utama yang Diidentifikasi

1. **Keterlambatan deteksi dini (*reactive collection*):** Risiko baru disadari saat tunggakan sudah membesar, bukan dari perubahan perilaku pembayaran dan utilisasi beberapa bulan sebelumnya.
2. **Prioritisasi penagihan belum berbasis *risk × exposure*:** Sumber daya tim *collection* berisiko terbagi merata antara akun bernilai kecil dan akun dengan potensi kerugian (*Expected Loss*) besar.
3. **Skor *black-box* sulit diaudit:** Tanpa penjelasan alasan di balik skor risiko, analis kredit dan supervisor lapangan sulit memvalidasi atau mempertanggungjawabkan tindakan kepada komite kredit maupun nasabah.
4. **Ketiadaan alat simulasi kebijakan yang cepat:** Manajemen membutuhkan media interaktif untuk menguji dampak perubahan ambang *cutoff* skor maupun asumsi kerugian (LGD) terhadap beban kerja tim dan *EL proxy*.

### Bukti Pola Risiko pada Data PoC

* *Default rate* keseluruhan mencapai **22,12%** pada 30.000 nasabah.
* Lonjakan risiko sangat tajam saat keterlambatan mencapai 2 bulan: **69,14%** pada `DPD 2M` dan **71,92%** pada `DPD 3M+`, dibanding **12,81%** pada nasabah `Revolving (Current)`.
* Nasabah di *tier* **Critical Risk** hanya berjumlah sekitar **14%** dari total populasi, namun menyumbang porsi terbesar dari total *EL proxy* (\~49,77% di *holdout* pada *cutoff* ≥ 0,45 dengan LGD ilustratif 45%).

---

## 2. Tujuan & Manfaat Sistem

**Tujuan Utama:** Merancang dan membangun prototipe sistem pendukung keputusan berbasis data (*Early Warning & Credit Portfolio Intelligence System*) yang mampu mendeteksi risiko gagal bayar lebih dini, menjelaskan alasan skor secara transparan, serta memungkinkan manajemen menyimulasikan kebijakan prioritas penagihan.

| Pemangku Kepentingan | Tujuan Spesifik | Manfaat Terukur & Operasional |
| :--- | :--- | :--- |
| **Direksi & Manajemen Risiko** | Pemantauan kesehatan & konsentrasi portofolio | KPI portofolio, HHI eksposur, dan *EL proxy* tersedia terpusat; mendukung simulasi *trade-off* risiko vs kapasitas secara *real-time*. |
| **Tim *Collection* & Remedial** | Prioritisasi daftar kontak harian berbasis PD × EAD | Fokus pada 14%–27% nasabah berisiko tertinggi yang mencakup \~50%–62% *EL proxy*, lengkap dengan tombol unduh CSV. |
| **Analis Kredit / *Underwriting*** | Evaluasi profil individu yang transparan | Penjelasan SHAP lokal per nasabah serta simulasi profil *What-If* membantu keputusan limit dan penagihan yang objektif. |
| **Tim Data, IT & *Governance*** | Pipeline *reproducible* & terpantau stabilitasnya | Artefak terpisah (`.parquet`, `.joblib`, `.json`), validasi skema, dan pemantauan *drift* berbasis PSI. |

---

## 3. Kebutuhan & Metode Pengolahan Data

### 3.1 Pemetaan Data PoC vs Produksi Bank AKP

| Kelompok Data | Data PoC (UCI) | Padanan Internal Bank AKP |
| :--- | :--- | :--- |
| Demografi & Fasilitas | `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | *Core banking*: plafon, tenor, produk, segmen debitur |
| Histori Pembayaran | `PAY_0`, `PAY_2`–`PAY_6` | Kolektibilitas OJK / DPD harian 6–12 bulan & riwayat restrukturisasi |
| Saldo & Arus Bayar | `BILL_AMT1`–`6`, `PAY_AMT1`–`6` | Baki debet, angsuran jatuh tempo, realisasi bayar |
| *Recovery* / Eksternal | Belum tersedia (LGD 45% & *EAD proxy* ilustratif) | Histori *recovery*/agunan (LGD aktual) & data SLIK/biro kredit |

### 3.2 Ringkasan Audit & Pembersihan Data (M1–M2)

* Ukuran dataset mentah: **30.000 baris × 25 kolom** (0 nilai kosong, 0 ID duplikat).
* *Remapping* transparan kode tak terdokumentasi: **345 baris** `EDUCATION` (kode 0, 5, 6 → *Others*) dan **54 baris** `MARRIAGE` (kode 0 → *Others*).
* Tagihan negatif (`BILL_AMT < 0`, **3.932 sel**) dipertahankan sebagai indikasi *overpayment*/kredit.
* Transformasi *wide-to-long* menggunakan `DuckDB SQL` untuk membentuk `monthly_history.parquet` dan matriks `roll_rate.parquet`.

### 3.3 *Feature Engineering* & Pemodelan (M3–M4)

* **50 fitur aktif:** 3 kategorikal (`SEX`, `EDUCATION`, `MARRIAGE`), 20 numerik mentah, dan **27 fitur perilaku rekayasa** (utilisasi 6 bulan dengan `ddof=0`, tren utilisasi & momentum tunggakan terhadap rata-rata 5 bulan sebelumnya, rasio pembayaran dengan *clipping* `[0, 2.0]`, serta `bill_growth_to_limit` yang di-*clip* `[-2.0, 2.0]`). Seluruh 27 rumus telah terverifikasi memiliki **`0` selisih** pada 30.000 baris antara M4 dan M5.
* **Anti-*leakage split*:** *Stratified split* 24.000 *train* (OOF) / 6.000 *holdout test*, kolom `ID` dikeluarkan, tanpa distorsi bobot kelas.
* **Model *Champion*:** `XGBoost` dengan *Isotonic Calibration* (`calibrated_pipeline`):
  * **ROC-AUC:** `0,7828` (vs Baseline Logistic Regression `0,7638`)
  * **KS Statistic:** `0,4351` (vs `0,3959`)
  * **PR-AUC:** `0,5656` (vs `0,5311`)
  * **Brier Score:** `0,13395` (vs `0,13829`)
* **Explainability & Stabilitas:** `TreeExplainer` SHAP pada ruang *log-odds* (`shap_data.parquet`, 13.000 × 13 format *long*) dan uji PSI (`0,00808`).

---

## 4. Konsep, Mekanisme, & Alur Kerja Sistem

Arsitektur memisahkan pelatihan (*offline pipeline*) dari penyajian (*serving layer* di Streamlit) melalui folder `artifacts/`:

```text
[1. Data Ingestion] -> [2. Audit & SQL (Pandera + DuckDB)] -> [3. Feature Engineering & HHI]
         -> [4. XGBoost + Isotonic + SHAP + PSI] -> [5. Decision Layer (Streamlit Dashboard)]
```

### Matriks *Score-to-Action* (4 *Risk Tier*)

1. **Low Risk (PD < 12%):** Pemantauan rutin standar; kandidat retensi atau penawaran *top-up*.
2. **Medium Risk (12% ≤ PD < 25%):** Pengingat pembayaran otomatis (*soft reminder*) menjelang jatuh tempo.
3. **High Risk (25% ≤ PD < 45%):** Evaluasi batas limit, *outbound call* terarah, dan pantau tren utilisasi.
4. **Critical Risk (PD ≥ 45%):** Prioritas utama tim *collection*/*remedial*, review pembekuan limit, dan opsi restrukturisasi dini.

**Prinsip *Human-in-the-Loop*:** Skor PD dan daftar prioritas berfungsi sebagai dukungan keputusan (*decision support*), bukan keputusan blokir/penagihan otomatis sepihak.

---

## 5. Rancangan Visualisasi / Prototipe Dashboard

Prototipe dibangun sebagai aplikasi *multi-page* Streamlit:

* **`0_Rancangan_Sistem_dan_Pertanyaan_Bisnis.py`:** Pertanyaan bisnis BQ1–BQ6 dan 6 komponen blueprint Bank AKP.
* **`1_Portfolio_Health_Overview.py`:** KPI utama, tren 6 bulan, dan indeks konsentrasi HHI.
* **`2_Risk_Segmentation_and_Roll_Rate.py`:** *Heatmap* *roll rate* DuckDB dan analisis segmen risiko.
* **`3_Individual_Scoring_and_Explainability.py`:** Pencarian nasabah, grafik SHAP lokal, dan simulasi profil baru (*What-If*).
* **`4_Policy_Simulator_and_Surveillance.py`:** 4 *slider* interaktif (`Ambang Cutoff PD`, `LGD`, `Mitigasi EAD`, `Turun PD via Outreach`), tombol *preset*, *Confusion Matrix*, kurva ROC/PR, PSI, dan ekspor CSV.

---

## 6. Strategi Implementasi & Indikator Keberhasilan

### Roadmap Implementasi Bertahap

| Fase | Durasi | Fokus Utama |
| :--- | :--- | :--- |
| **Fase 1 — Fondasi Data & *Shadow Mode*** | Bulan 1–2 | Pemetaan *core banking*, definisi *default* & LGD aktual, jalan bayangan tanpa ubah kebijakan. |
| **Fase 2 — *Pilot* Terkendali & Validasi OOT** | Bulan 3–4 | Uji coba 1–2 cabang (*champion/challenger*), validasi *out-of-time* (OOT), umpan balik SHAP. |
| **Fase 3 — Integrasi & Tata Kelola** | Bulan 5–6 | Integrasi ke alur *collection*/CRM, SOP *Score-to-Action*, RBAC, dan pelatihan pengguna. |
| **Fase 4 — Pemantauan & *Retraining*** | Bulan 7+ | Cek PSI bulanan, evaluasi kalibrasi kuartalan, *retraining* berkala, dan pengayaan data SLIK. |

### Indikator Keberhasilan (KPI)

* **Kualitas Model (OOT):** Menjaga ROC-AUC, KS, dan Brier Score unggul di atas baseline sederhana.
* **Stabilitas Data:** PSI `< 0,10` (Stabil), `0,10–0,25` (Investigasi), `> 0,25` (Wajib kalibrasi/*retrain*).
* **Efisiensi Penagihan:** Peningkatan porsi *EL* tercakup dibanding prioritisasi manual/acak pada kapasitas staf yang sama.
* **Kualitas Portofolio:** Penurunan *roll rate* `DPD 1M → 2M+` dan peningkatan *cure rate* pada unit *pilot*.
* **Tata Kelola:** Kepatuhan terhadap UU PDP, regulasi manajemen risiko perbankan/OJK, audit log 100%, serta pemeriksaan bias demografi berkala.