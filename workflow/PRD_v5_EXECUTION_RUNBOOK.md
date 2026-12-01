# PRD Eksekusi v5.1 (Operational Runbook & Engineering Spec)
## Panduan Eksekusi End-to-End `EXP_018`–`EXP_019` (Kaggle Cloud Non-Submission) & Finalisasi Portfolio Private 70%

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **5.1 — Execution PRD & Operational Runbook** |
| **Status** | **DRAFT SIAP REVIEW — BELUM DIEKSEKUSI** *(Zero commands / zero submissions executed)* |
| **PRD Induk** | [`PRD_v5_MASTER_STRATEGY_CATBOOST_IMBALANCED_TUNED_CV.md`](PRD_v5_MASTER_STRATEGY_CATBOOST_IMBALANCED_TUNED_CV.md) |
| **PRD Evaluasi** | [`PRD_v5_EVALUATION_FRAMEWORK.md`](PRD_v5_EVALUATION_FRAMEWORK.md) |
| **Tanggal** | 25 November 2026 (Sisa waktu: 3,5 hari menuju 28 Nov 2026 23:59 WIB) |
| **Lingkungan Komputasi** | **Kaggle Cloud Private Kernel (GPU P100/T4 + 4 vCPU + 16–30 GB RAM)** + Orkestrasi Lokal R (`R-4.6.1`) |
| **Aturan Non-Negotiable** | 100% Apache Parquet (`.parquet`), Zero CSV, Bit-Exact Folds (`feb32c5146ef34de`), Zero One-Shot Models, Zero Autonomous Submission |

---

## 1. Arsitektur Eksekusi End-to-End (4 Track Terkendali)

```mermaid
flowchart TD
    Pre["PRE-FLIGHT CHECK (Lokal — 0 Submit)<br/>1. Verifikasi 0 file .csv di repo<br/>2. py_compile engine Python + R parse()<br/>3. Verifikasi Bit-Exact Fold SHA-256 feb32c5146ef34de<br/>4. Verifikasi judul Kernel <= 50 karakter"]

    Pre --> T1["TRACK 1 (Opsional — Fase 1 Diagnostik)<br/>Hanya dengan izin eksplisit pengguna:<br/>Audit Discussion + 2 Uji Diagnostik EXP_017 ENS_1<br/>(@37.5% Bayes-Opt vs @13.34% Vertex)"]

    Pre --> T2["TRACK 2 (Fase 2 — EXP_018 Kaggle Cloud NON-SUBMISSION)<br/>Slug: sta1581-exp018-fe6-imbal-catboost<br/>FE v6 (60+ fitur) + 4-Gate Nested FS +<br/>Data-Level (ROS/RUS/SMOTE/SMOTE-NC/ADASYN/ENN) vs<br/>Model-Level (scale_pos_weight+max_delta_step/Penalty/Focal/EasyEns/Cascade) +<br/>6 Variasi CatBoost Tuned (Optuna TPE)"]

    T2 --> Pull2["Pull 8 Artefak .parquet EXP_018 -> Audit Gates E1-E12"]
    Pull2 --> T3["TRACK 3 (Fase 3 — EXP_019 Kaggle Cloud NON-SUBMISSION)<br/>Slug: sta1581-exp019-grand-tuned-fusion<br/>Gabungkan pemenang EXP_018 + Upgraded Multi-Gamma SVR/SVM +<br/>Tuned Spline/KNN/Parametric/TabMLP +<br/>Nested Meta-Stacker + Segmented Cal (X8=0 vs X8>0) + 5-Seed Avg"]

    T3 --> Pull3["Pull 8 Artefak .parquet EXP_019 -> Audit Gates E1-E12"]
    Pull3 --> T4["TRACK 4 (Fase 4 — Final Portfolio & Deliverable STA1581)<br/>1. Proposal 2 Final Submissions (Wajib Izin Pengguna)<br/>2. Pilih Manual 2 Final di Kaggle sebelum 28 Nov 23:59<br/>3. Render Laporan RMarkdown HTML + Slide Presentasi PDF (20 mnt)"]
```

---

## 2. Pelajaran Rekayasa Kritis dari `EXP_014` & `EXP_017` (*Mandatory Engineering Guardrails*)

Sebelum satu baris kode pun dikirim ke Kaggle Cloud, setiap skrip `EXP_018` dan `EXP_019` **WAJIB** menerapkan 7 pengaman operasional yang telah terbukti mencegah kegagalan/timeout:

| No | Risiko Kegagalan Historis | Pengaman Wajib dalam Runbook v5.1 |
| :---: | :--- | :--- |
| **1** | Kaggle API `400 Bad Request: title > 50 chars` (`EXP_017`) | Seluruh `-Title` kernel wajib $\le 45$ karakter & slug cocok persis dengan judul (*slugified*). |
| **2** | Bottleneck 70+ menit `LinearSVR(dual=True)` pada 36k×1.200 (`EXP_017` v1) | Nystroem SVR/SVM WAJIB memakai primal Trust-Region Newton (`dual=False`, `squared_epsilon_insensitive` untuk Nystroem SVR; Exact L1 `SVR(kernel='rbf')` dijalankan via parallel balanced bags). |
| **3** | KD-Tree lambat pada ruang 30D–60D (`SMOTE`/`SMOTE-NC`/`ENN`/`Tomek`/`KNN`) | Seluruh `NearestNeighbors` & `KNeighborsClassifier` wajib menggunakan `algorithm='brute', n_jobs=-1` (memanfaatkan OpenBLAS GEMM, 15–20× lebih cepat pada dimensi tinggi!). |
| **4** | `imblearn` version mismatch pada Docker Kaggle (`sklearn 1.6+`) | Implementasi **100% Self-Contained Pure NumPy + Sklearn BLAS** untuk `ROS`, `RUS`, `SMOTE`, `SMOTE-NC` (dengan penalti median-SD + *majority vote* kategori + *stratum lock*), `Borderline-SMOTE`, `ADASYN`, `Tomek Links`, `ENN`, `EasyEnsemble`, dan `BalanceCascade`! |
| **5** | Windows App Control memblokir `nanoparquet.dll` lokal | Seluruh skrip R menyertakan *seamless fallback* `read_pq_via_pyarrow` / `write_pq_via_pyarrow` (terbukti 100% sukses di `EXP_017` lokal & cloud, 0 CSV!). |
| **6** | *CV Fold Drift* lokal (`1581`) vs Kaggle (`42`) pada `EXP_014` | Sematkan vektor 45.000 fold terkompresi zlib+base64 dari `data/cv_folds.parquet` dengan *hard assertion* `sha256[:16] == "feb32c5146ef34de"`. |
| **7** | Sintaks raw string R `r"---(...)---"` & Python f-string newline | Gunakan delimiter R murni `r"-----(...)-----"`, wajib lolos `py_compile` + `Rscript parse()` + verifikasi paritas fold lokal SEBELUM push ke Kaggle! |

---

## 3. Spesifikasi Eksekusi Rinci per Track

### 3.1 Track 2 — Eksekusi `EXP_018` (Kaggle Cloud **NON-SUBMISSION**)
- **Berkas Baru yang Akan Dibangun:**
  - Config: `configs/exp_018_fe6_imbalanced_catboost_tuned.yaml`
  - Skrip R Orkestrator: `modeling_script/21_exp018_fe6_imbalanced_catboost_kaggle.R`
- **Target Kaggle Private Kernel:**
  - `-KernelSlug`: `sta1581-exp018-fe6-imbal-catboost`
  - `-Title`: `STA1581 EXP018 FE6 Imbalanced CatBoost Tuned` *(44 karakter $\le 50$)*
  - `-EnableGpu`: `true` *(CatBoost GPU/CPU + XGBoost CUDA `hist` + 4 vCPU)*
  - `isPrivate = true`, **0 submission kompetisi**.
- **Urutan Komputasi di Dalam Kernel `EXP_018` (Estimasi Total Runtime: 14–22 menit):**
  1. **Tahap 1 — Verifikasi Invarian (~5 detik):** Muat data `/kaggle/input`, urutkan `ID`, decode & verifikasi SHA-256 fold `feb32c5146ef34de`, pastikan `ID` tidak masuk matriks fitur.
  2. **Tahap 2 — Konstruksi FE v6 Statis (`F0`–`F5`) + Fitur In-Fold (`F6` Target Encoding & `F7` Manifold/KNN Density) (~45 detik):**
     - `F0`–`F5` deterministik (termasuk `n_rec_3m = round(3*X10)`, `n_reg_3m = round(3*X11)`, flag nol palsu `X3==0 & X2>0`, `X8>0 & X9==0`, `hhi_spend_concentration`, `workhour_voice_rev`, serta kolom `cat_*` untuk CatBoost).
     - `F6` (Empirical Bayes Smoothed OOF Target Encoding, $m=50$) dan `F7` (Prototype Centroid Distances + Multi-Scale KNN Density $k \in \{30, 100\}$) dihitung **strictly nested inner-fold di dalam setiap `tr_mask`**.
  3. **Tahap 3 — 4-Gate Nested Feature Selection (~90 detik):**
     - Evaluasi Variance/Collinearity (`FS-1`), OOF Permutation Importance (`FS-2`), 30×–50× Null-Importance Shadow Test (`FS-3`), dan Group Ablation `F1..F7` (`FS-4`).
     - Menghasilkan 3 *feature views* resmi: `FS_CatBoost` (Num + Native `cat_features`), `FS_GBDT_Trees`, dan `FS_Kernel_Param` ($|\rho| < 0.85$).
  4. **Tahap 4 — Ablasi Terkontrol Level Data vs Level Model (100% Tuned — *Zero One-Shot*! ~6–8 menit):**
     Pada backbone **XGBoost** & **LightGBM** (masing-masing dituning via Optuna TPE **Inner 3-Fold CV** terhadap $J_{\text{opt}} = \text{ROC-AUC} + 0.15\cdot\text{PR-AUC} - 0.25\cdot\text{Brier}$):
     - *Kontrol:* `M0_Natural_Tuned`
     - *Level Data (In-Fold + Tuned `sampling_ratio` & `k`):* `D1_ROS_Tuned`, `D2_RUS_Single_Tuned`, `D3_SMOTE_RG_Tuned`, `D4_SMOTE_NC_Strat_Tuned`, `D5_BorderSMOTE_Tuned`, `D6_ADASYN_Tuned`, `D7_SMOTE_Tomek_Tuned`, `D8_SMOTE_NC_ENN_Tuned`, `D9_ROS_Tomek_Tuned`
     - *Level Model (In-Fold + Tuned Penalty/Loss):* `M1_XGB_SPW_MaxDelta_Tuned` (`scale_pos_weight` + `max_delta_step`), `M2_LGB_CostSens_Tuned`, `M3_XGB_Focal_Tuned`, `M4_LGB_EffNum_Tuned`, `M5_XGB_EasyEns_Tuned`, `M6_LGB_EasyEns_Tuned`, `M7_XGB_BalanceCascade_Tuned`, `M8_Hybrid_SMOTENC_SPW_Tuned`
     - Seluruhnya dikalibrasi balik via **Exact Bayes Prior-Shift (Elkan 2001)** + **In-Fold Platt Calibration**!
  5. **Tahap 5 — CatBoost Deep Tuning Suite (6 Variasi — 100% Optuna Tuned! ~7–10 menit):**
     - `CB1_NativeCat_Ordered` (Optuna 35–40 trials, `cat_features` + `Ordered` + `max_ctr_complexity`)
     - `CB2_Symmetric_Optuna` (Optuna 50–60 trials, `depth`, `l2_leaf_reg`, `random_strength`, `bootstrap_type ∈ {Bayesian, Bernoulli, MVS}`, `border_count`, `auto_class_weights ∈ {None, SqrtBalanced, Balanced}`)
     - `CB3_Lossguide_MVS` (Optuna 30–35 trials, `grow_policy='Lossguide'` + `MVS`)
     - `CB4_Depthwise_Tuned` (Optuna 25–30 trials, `grow_policy='Depthwise'`)
     - `CB5_FocalLoss_Tuned` (Optuna 25–30 trials, Native `Focal` + Platt Cal)
     - `CB6_EasyEnsemble_Tuned` (Optuna 25 trials + 10× Balanced 1:1 Bags + Bayes Shift Cal)
  6. **Tahap 6 — Nested Meta-Ensemble Sementara + Segmented Calibration (`X8==0` vs `X8>0`) + Export 8 Artefak `.parquet` (~60 detik).**

### 3.2 Track 3 — Eksekusi `EXP_019` (Grand Multi-Paradigm Fusion — Kaggle Cloud **NON-SUBMISSION**)
- **Prasyarat:** `EXP_018` lolos Evaluation Gates `E1`–`E5`!
- **Berkas:**
  - Config: `configs/exp_019_grand_tuned_fusion.yaml`
  - Skrip R: `modeling_script/22_exp019_grand_tuned_fusion_kaggle.R`
  - Target Kernel Slug: `sta1581-exp019-grand-tuned-fusion` (`Title`: `STA1581 EXP019 Grand Tuned Multi-Family`)
- **Isi Eksekusi (Estimasi Runtime: 15–22 menit):**
  - Melatih ulang *top winners* dari `EXP_018` (CatBoost Suite + XGB/LGB EasyEnsemble/BalanceCascade/CostSens/Best Data-Level) pada *winning feature view* (`FS_CatBoost`, `FS_GBDT_Trees`) dengan **5-Seed Averaging**!
  - Melatih versi **100% Upgraded & Tuned (Zero One-Shot)** dari makro-famili non-pohon `EXP_017` pada `FS_Kernel_Param` (RankGauss rendah kolinearitas):
    - `B_MultiGamma_Nystroem_SVR_Tuned` (`n_components=1800`, multi-$\gamma$, Optuna 30 trials)
    - `B_MultiGamma_Nystroem_SVM_Tuned` (`n_components=1800`, multi-$\gamma$, Optuna 30 trials)
    - `B_Exact_Bagged_RBF_SVR_Tuned` & `SVC_Tuned` (parallel balanced bags)
    - `C_Spline_GAM_Tuned` (Optuna 30 trials: `n_knots`, `degree`, `knots`, `C`, `pos_weight`)
    - `C_KernelRidge_RBF_Tuned` & `C_KNN_MultiScale_Tuned`
    - `D_ElasticNet_Inter_Tuned`, `D_Shrinkage_LDA_Tuned`, `D_Platt_RegQDA_Tuned`, `D_Platt_RankGauss_GNB_Tuned`
    - `E_TabMLP_ResFocal_Tuned` (Optuna 25 trials GPU + 3-seed averaging)
  - Membangun **3 Strictly Nested Meta-Ensembles** (`ENS_FINAL_LOGIT` dengan tuning L2 $\lambda$ in-fold, `ENS_FINAL_SIMPLEX`, `ENS_FINAL_RANK`) + **Segmented Calibration (`X8==0` vs `X8>0`)** + **5-Regime Threshold Outputs**!

### 3.3 Track 1 (Opsional — Fase 1 Diagnostik) & Track 4 (Portfolio 2 Final Submissions + Deliverables)
- **Strict Human-in-the-Loop Gate:** **TIDAK ADA** pemanggilan `tools/submit.ps1` pada Track 1 maupun Track 4 tanpa proposal eksplisit berisi nama berkas `.parquet`, SHA-256, proporsi positif, risiko, dan persetujuan tertulis dari Anda.
- **Kompilasi Deliverable Akademis (Track 4):**
  - Kompilasi sintaks lengkap ke `.html` via RMarkdown (`rmarkdown::render(...)`).
  - Penyusunan dokumen presentasi `.pdf` (durasi 20 menit) mencakup seluruh cerita riset `EXP_001`–`EXP_019`.

---

## 4. Kontrak Skema Artefak Keluaran Wajib (100% Apache Parquet — Zero CSV)

Seluruh artefak disimpan di `/kaggle/working/` dan ditarik via `tools/kaggle_pull.ps1` ke `modeling_script/output/`:

| No | Berkas `.parquet` (`EXP_018` / `EXP_019`) | Isi & Kegunaan Audit |
| :---: | :--- | :--- |
| 1 | `exp_01X_model_benchmark.parquet` | Skor lengkap seluruh model & meta-ensemble: `OOF_AUC`, `Fold_AUC_SD`, `PR_AUC`, `Brier`, `LogLoss`, `ECE`, `Mean_Prob`, `BA_NestedOpt`, `BA_SegmentedOpt`, `BA_Prior1867`, `BA_Vertex1334`, `BA_Valley1286`, `Delta_AUC`, `Bootstrap_SE`, `Z_Score`, `Inner_Outer_Gap`, `Train_Sec` |
| 2 | `exp_01X_imbalanced_matrix.parquet` | Komparasi head-to-head seluruh metode Level Data (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-NC+ENN`) vs Level Model (`scale_pos_weight`+`max_delta_step`, `Penalty Cost`, `Focal`, `Effective Number`, `EasyEnsemble`, `BalanceCascade`, `Hybrid`) |
| 3 | `exp_01X_feature_selection_audit.parquet` | Skor 4-Gate Nested Feature Selection (Variance, OOF Permutation Drop, Null-Importance p95, Stability, Group Ablation) + penugasan ke `FS_CatBoost`, `FS_GBDT`, `FS_Kernel_Param` |
| 4 | `exp_01X_tuning_trials_log.parquet` | Bukti audit **Zero One-Shot**: seluruh *trial* Optuna/Grid, parameter terbaik per fold, `Inner_CV_Obj`, `Outer_OOF_AUC`, dan `Inner_Outer_Overfit_Gap` |
| 5 | `exp_01X_diversity_correlation.parquet` | Matriks korelasi Spearman OOF lintas makro-famili |
| 6 | `exp_01X_meta_weights.parquet` | Bobot rata-rata & SD 5-fold dari Nested Meta-Stackers |
| 7 | `oof_predictions_exp_01X.parquet` | 45.000 baris `ID`, `fold`, `Y_true` + probabilitas OOF terkalibrasi (bit-exact `feb32c5146ef34de`) |
| 8 | `test_probabilities_exp_01X.parquet` | 5.000 baris `ID` + probabilitas test terkalibrasi (**TIDAK DISUBMIT**) |

---

## 5. Daftar Perintah Operasional Standar (Siap Pakai Pasca-Persetujuan)

```powershell
# 1. Pre-flight check lokal (0 CSV + syntax + bit-exact fold check)
(Get-ChildItem -Recurse -Filter "*.csv" | Measure-Object).Count

# 2. Push & Jalankan EXP_018 di Kaggle Cloud (PRIVATE | GPU | NON-SUBMISSION)
powershell -ExecutionPolicy Bypass -File tools/kaggle_run.ps1 `
  -ScriptPath "modeling_script/21_exp018_fe6_imbalanced_catboost_kaggle.R" `
  -KernelSlug "sta1581-exp018-fe6-imbal-catboost" `
  -Title "STA1581 EXP018 FE6 Imbalanced CatBoost Tuned" `
  -EnableGpu true

# 3. Tarik 8 Artefak Parquet EXP_018 (NON-SUBMISSION)
powershell -ExecutionPolicy Bypass -File tools/kaggle_pull.ps1 `
  -KernelSlug "sta1581-exp018-fe6-imbal-catboost" `
  -OutDir "modeling_script/output"

# 4. Push & Jalankan EXP_019 Grand Fusion (PRIVATE | GPU | NON-SUBMISSION)
powershell -ExecutionPolicy Bypass -File tools/kaggle_run.ps1 `
  -ScriptPath "modeling_script/22_exp019_grand_tuned_fusion_kaggle.R" `
  -KernelSlug "sta1581-exp019-grand-tuned-fusion" `
  -Title "STA1581 EXP019 Grand Tuned Multi-Family" `
  -EnableGpu true

# 5. Tarik 8 Artefak Parquet EXP_019
powershell -ExecutionPolicy Bypass -File tools/kaggle_pull.ps1 `
  -KernelSlug "sta1581-exp019-grand-tuned-fusion" `
  -OutDir "modeling_script/output"
```

---

## 6. Protokol Penanganan Kegagalan (*Failure Recovery & Rollback*)

1. **Kernel Timeout / Bottleneck:** Jika satu fold memakan waktu $> 5$ menit (estimasi total $> 30$ menit), batalkan/timpa versi dengan menurunkan jumlah trial Optuna non-kritis (tetap $\ge 20$ trials — **tidak pernah** kembali ke one-shot!) atau memecah `EXP_018` menjadi `EXP_018a` (FE+FS+Imbalanced Matrix) dan `EXP_018b` (CatBoost 6-Variant Optuna Suite) yang berbagi fold `feb32c5146ef34de`.
2. **Degradasi Fitur (`F6`/`F7` Overfit):** Jika `F6` (OOF Target Encoding) atau `F7` (KNN Density) gagal meningkatkan CV $> 1\,\text{SE}$ atau menyebabkan `Inner_Outer_Gap > 0.015`, otomatis *rollback* ke `F0–F5` + 30 fitur terkurasi.
3. **Kegagalan Konvergensi Model Individual:** Setiap base learner dibungkus *exception guard* yang mencatat status gagal ke log tanpa menggagalkan seluruh pipeline 5-fold.
