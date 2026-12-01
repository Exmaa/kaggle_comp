# Audit Forensik, Kritik & Revisi PRD Eksisting (v1, v2, v3) Sebelum Eksekusi EXP_017

| Metadata | Detail |
| :--- | :--- |
| **Dokumen** | Audit Kritis & Matriks Revisi PRD (`PRD.md`, `PRD_v2.md`, `PRD_v3_MAXIMUM_ENSEMBLE_FUSION.md`) |
| **Tanggal Audit** | 25 November 2026 (H-3,5 menuju deadline 28 Nov 2026) |
| **Tim** | `pecutAI` — Praktikum Sains Data (`STA1581`), IPB University |
| **Tujuan** | Mengidentifikasi celah matematis, bug leakage, dan blind-spot arsitektur pada seluruh PRD sebelumnya **SEBELUM** mengeksekusi eksperimen `EXP_017` di Kaggle Cloud (Non-Submission) |

---

## 1. Audit Forensik Terhadap Setiap PRD yang Sudah Ada

### A. Evaluasi [`workflow/PRD.md`](PRD.md) (PRD v1 — Baseline MVP)
- **Kekuatan:** Kamus data `X1`–`X11` akurat (termasuk identifikasi *zero-inflation* 32,6% pada `X8`/`X9` dan pola rata-rata 3-bulanan `.0/.3/.7` pada `X10`/`X11`), metrik resmi Balanced Accuracy terdefinisi jelas, dan alur 4 tahap modular bebas-CSV.
- **Kelemahan Kritis:**
  1. Hanya mencakup model tunggal (Vanilla XGBoost) tanpa variasi paradigma (*no non-tree, no kernel, no parametric, no non-parametric*).
  2. Penanganan *class imbalance* (18,67% vs 81,33%) hanya mengandalkan *post-hoc thresholding* tanpa menguji *cost-sensitive learning*, *resampling* in-fold, maupun *balanced bagging*.
  3. Tidak menyediakan spesifikasi preprocessing khusus model berbasis jarak/kernel (seperti `RankGauss` / `PowerTransformer`), padahal fitur moneter `X2`, `X6`, `X8`, `X9` sangat miring (*heavy-tailed*).

### B. Evaluasi [`workflow/PRD_v2.md`](PRD_v2.md) (PRD v2 — Decision-Driven Workflow)
- **Kekuatan:** Paling disiplin secara metodologis! Memperkenalkan Gate 0 probes, aturan signifikansi statistik $\Delta\text{CV} > 2 \times \text{SE}$, larangan tuning ke Public LB (`FR-8.3`), preprocessing in-fold `log1p`/quantile untuk non-pohon (`FR-2.2`), serta cetak biru model zoo (`FR-5.4`: kNN, SVM-RBF, MLP, GAM).
- **Kelemahan Kritis & Pelanggaran Implementasi:**
  1. **Gap Eksekusi Nyata (Unimplemented Requirements):** `FR-2.4` (SMOTE/undersampling) dan `FR-5.4` (SVM-RBF tuned) tertulis di dokumen, tetapi **tidak pernah diimplementasikan secara penuh & ter-tuning pada satu pun eksperimen `EXP_001`–`EXP_016`**! Uji SVM sebelumnya hanyalah skrip *scratch* 1 fold pada subset 10k–15k baris tanpa transformasi `RankGauss`/tuning $(C, \gamma)$.
  2. **Absennya SVR & Kalibrasi Prior-Shift:** Tidak menyertakan **SVR** (*Support Vector Regression* dengan $\epsilon$-insensitive loss) untuk estimasi skor kontinyu tahan *label noise*, dan tidak mewajibkan **Bayes Prior-Shift Correction** saat menggabungkan model hasil *resampling* ($\pi' = 0.50$) dengan model ber-prior alami ($\pi = 0.1867$).
  3. **Asumsi Komputasi Usang (`NFR-3`):** Mengasumsikan seluruh eksperimen berjalan di laptop lokal $< 15$ menit, padahal tuning SVM/SVR, multi-resampling, dan ensemble lintas-famili pada 45.000 baris menuntut akselerasi **Kaggle Cloud Private Kernel (Non-Submission)**.

### C. Evaluasi [`workflow/PRD_v3_MAXIMUM_ENSEMBLE_FUSION.md`](PRD_v3_MAXIMUM_ENSEMBLE_FUSION.md) (PRD v3 — GUSE-MF)
- **Kekuatan:** Memperkenalkan kerangka eksekusi Kaggle Cloud + fokus pada multi-tier ensemble.
- **6 Cacat Kritis & Bukti Empiris Kegagalan (`EXP_014`):**
  1. **CRITICAL BUG — Second-Order OOF Distillation Leakage (Terbukti di `EXP_014`):**
     Pada `modeling_script/17_exp014_feature_selected_ensemble_kaggle.R` baris 481–511, model *Student* di fold $k$ dilatih memakai target lunak `oof_super[tr_mask]`. Masalah fatalnya: nilai `oof_super[tr_mask]` dihasilkan oleh base models yang **pernah dilatih menggunakan `y[va_mask]`** (dan bobot `opt_w` dioptimalkan menggunakan seluruh `y` 45.000 baris!). Akibatnya sinyal label `va_mask` bocor ke pelatihan Student $\to$ OOF AUC melonjak semu dari `0.77701` ke **`0.78664`**, sementara skor Kaggle justru **turun ke `0.52843`**!
  2. **CRITICAL BUG — CV Fold Drift (`seed=1581` vs `seed=42`):**
     Di lokal, seluruh eksperimen menggunakan `data/cv_folds.parquet` (`seed = 1581`, checksum `feb32c5146ef34de`). Di Kaggle Cloud, berkas `cv_folds.parquet` tidak tersedia di `/kaggle/input`, sehingga `EXP_014` jatuh ke *fallback* `set.seed(42)`. Akibatnya prediksi OOF Kaggle tidak lagi selaras baris-per-fold dengan eksperimen lokal (`EXP_001`–`EXP_016`)!
  3. **Ketimpangan Diversitas Model (Tree-Heavy Monoculture):**
     4 dari 5 base learner di `PRD_v3` adalah pohon (LGB, CatBoost, XGB, ExtraTrees). **Nol** SVM, **nol** SVR, **nol** non-parametrik (KNN/Kernel Ridge/Splines), dan **nol** parametrik (ElasticNet, Shrinkage-LDA, Regularized-QDA, RankGauss-GaussianNB).
  4. **Nol Eksplorasi Penanganan Imbalanced Data:**
     `PRD_v3` tidak pernah menguji secara sistematis *Cost-Sensitive*, *SMOTE*, *Borderline-SMOTE*, *SMOTE-Tomek*, maupun *EasyEnsemble (Balanced 1:1 Bagging)* secara in-fold.
  5. **Overfitting Ambang Batas ke Public LB (Melanggar `PRD_v2 FR-8.3` & `AGENTS.md Rule 3`):**
     `PRD_v3` Tahap 7 mengunci prediksi hanya pada `13,34%` (667 baris) dan `12,86%` (643 baris) berbasis probing Public LB 30%. Ini memotong Recall ke $\approx 35\%$ (local BA anjlok ke `0.64` dari potensi sejati `0.71+` pada Nested-CV Bayes-Optimal threshold $\approx 34$–$38\%$ positive rate!).
  6. **Gap Implementasi PRD vs Kode:** `PRD_v3` menjanjikan Optuna 150 trials, TabResNet-GLU, Cascade Hurdle, Prototype Distances, dan Isotonic Calibration, tetapi separuhnya tidak dieksekusi di `EXP_014`.

---

## 2. Matriks Revisi & Enhancement (PRD v1–v3 $\to$ PRD v4.1)

| ID Cacat | Sumber Cacat | Diagnosis Akar Masalah | Revisi & Enhancement Wajib pada PRD v4.1 |
| :---: | :--- | :--- | :--- |
| **C1** | PRD v3 Tahap 6 (`EXP_014`) | *Second-Order OOF Leakage* pada distillation & meta-weighting global | **Hard Ban** atas global OOF blending/distillation! Seluruh meta-learner (Stacking, Simplex, Calibrator) WAJIB dijalankan dengan **Strict Nested In-Fold Cross-Validation** (fit meta-bobot murni pada `tr_mask`, evaluasi pada `va_mask`). |
| **C2** | PRD v3 / Kaggle Script | *CV Fold Drift* antara lokal (`seed=1581`) dan Kaggle (`seed=42`) | **Deterministic Fold Embedding:** Sematkan vektor 45.000 fold terkompresi (zlib+base64, ~21 KB) dari `data/cv_folds.parquet` dengan verifikasi hash **SHA-256 `feb32c5146ef34de`** di dalam skrip R. |
| **C3** | PRD v2 & v3 | Absennya SVM & SVR ter-tuning + preprocessing raw yang merusak kernel RBF | **Dedicated Dual-Pipeline Preprocessing:** Pohon memakai fitur mentah + 30 FE; SVM, SVR, KNN, Neural, & Parametrik WAJIB memakai **In-Fold QuantileTransformer (RankGauss) + StandardScaler** (bebas outlier $z > 20\sigma$ dari `monetary_polarity` dan `X9`). |
| **C4** | PRD v1–v3 | Tidak ada komparasi sistematis penanganan *Imbalanced Data* | **6-Regime In-Fold Imbalanced Ablation:** Bandingkan secara adil (1) Natural Prior, (2) Cost-Sensitive (`scale_pos_weight = 4.356`), (3) In-Fold SMOTE, (4) In-Fold Borderline-SMOTE, (5) In-Fold SMOTE+Tomek, (6) EasyEnsemble (Balanced 1:1 Multi-Bagging) — plus **Bayes Prior-Shift Calibration** sebelum stacking! |
| **C5** | PRD v3 | Monokultur pohon (4/5 base models adalah tree) | **5-Macro-Family Orthogonal Model Zoo (18–20 Model):** (A) Non-Linear Ensembles (LGB, CatBoost, XGB, HistGB, ExtraTrees, BalancedRF, TabMLP-Focal), (B) Tuned SVM & SVR (LinearSVC-Calibrated, Nystroem-RBF-SVM, Balanced-Bagged Exact RBF-SVC, Nystroem-RBF-SVR, Balanced-Bagged Exact RBF-SVR), (C) Non-Parametric (Multi-Scale Distance-KNN, Spline-GAM, Kernel Ridge), (D) Parametric (ElasticNet-Logit, Shrinkage-LDA, Regularized-QDA, RankGauss-GaussianNB). |
| **C6** | PRD v3 Tahap 7 | Mengunci threshold ke 13,34% (Public LB overfitting) | **Multi-Regime Nested-CV Evaluation:** Laporkan Balanced Accuracy pada 4 rezim secara serentak: (1) **Nested-CV Optimal BA ($t^*_{\text{nested}}$)**, (2) **Prior $\pi = 18.67\%$**, (3) **Vertex $13.34\%$**, (4) **Valley $12.86\%$**, ditambah **ROC-AUC ± Bootstrap SE, PR-AUC, Brier Score, ECE, & Teacher-Sim Minimax BA**. |
| **C7** | PRD v3 | Tidak memisahkan R&D Cloud dari Submission Kompetisi | **Strict Non-Submission Cloud Sandbox:** Eksekusi `EXP_017` di Kaggle Private Kernel murni untuk komputasi & audit ilmiah (**0 submission Kaggle**). |

---

## 3. Keputusan Revisi Terhadap PRD Sebelumnya

1. **`workflow/PRD.md` (v1):** Dipertahankan sebagai referensi **Kamus Data** dan spesifikasi MVP historis.
2. **`workflow/PRD_v2.md` (v2):** Dipertahankan sebagai **Konstitusi Disiplin Validasi** ($\Delta > 2\text{SE}$, anti-leakage, anti-LB-overfitting), dan dilengkapi oleh PRD v4.1 untuk aspek komputasi Cloud, Imbalanced Engineering, SVM/SVR, dan Multi-Family Ensemble.
3. **`workflow/PRD_v3_MAXIMUM_ENSEMBLE_FUSION.md` (v3):** **DITANDAI *SUPERSEDED* (DIGANTIKAN)** pada Tahap 6–7 akibat temuan C1 (2nd-order distillation leakage) dan C5 (kurangnya keragaman SVM/SVR/Imbalanced/Parametrik/Non-Parametrik). Digantikan sepenuhnya oleh **PRD v4.1 (`PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md`)**.
