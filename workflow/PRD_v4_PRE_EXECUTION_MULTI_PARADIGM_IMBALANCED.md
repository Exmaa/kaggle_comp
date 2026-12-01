# PRD v4.1 (Pre-Execution — Revised & Enhanced): Multi-Paradigm Imbalanced Ensemble with Tuned SVM, SVR, Non-Parametric & Parametric Fusion (`EXP_017`)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **4.1 — Revised & Enhanced Pre-Execution PRD** (menggantikan Draft v4.0 setelah Audit Kritis v1–v3) |
| **Tanggal** | 25 November 2026 |
| **Tim Peneliti** | `pecutAI` — Praktikum Sains Data (`STA1581`), IPB University |
| **Lingkungan Eksekusi** | **Kaggle Cloud Private Kernel (NON-SUBMISSION R&D Sandbox)** |
| **Kebijakan Submission** | **STRICTLY ZERO SUBMISSION** (Hanya komputasi cloud & evaluasi artefak Parquet lokal) |
| **Format Data Wajib** | **100% Apache Parquet (`.parquet`) — Zero CSV** |
| **Orkestrasi Wajib** | R (`modeling_script/20_exp017_imbalanced_svm_svr_multi_family_kaggle.R`) |
| **Audit Prasyarat** | [`PRD_AUDIT_CRITIQUE_v1_to_v3.md`](PRD_AUDIT_CRITIQUE_v1_to_v3.md) |
| **Runbook Eksekusi** | [`PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md`](PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md) |

---

## 1. Kerangka GIPO (`Goals -> Input -> Process -> Output`)

### 1.1 Goals (G) — Tujuan Ilmiah & Kriteria Keberhasilan Terukur
1. **G1 (Imbalanced Data Ablation):** Mengukur secara objektif dan bebas-leakage dampak **6 strategi penanganan data timpang** ($\pi = 18.67\%$, rasio $1 : 4.356$) pada performa ROC-AUC, PR-AUC, Brier Score, dan Nested-CV Balanced Accuracy.
2. **G2 (Tuned SVM & SVR Mastery):** Membangun, mem-preprocessing dengan benar (*In-Fold RankGauss*), dan men-tuning secara sistematis famili **Support Vector Machine (SVM: Linear + Nystroem-RBF + Balanced-Bagged Exact RBF-SVC)** serta **Support Vector Regression (SVR: Nystroem-RBF-SVR + Balanced-Bagged Exact RBF-SVR)** untuk membuktikan kapasitas margin geometris & $\epsilon$-insensitive loss pada data telekomunikasi.
3. **G3 (True Cross-Paradigm Diversity):** Menyatukan **5 Makro-Famili Matematis Ortogonal** dalam satu kerangka validasi identik:
   - **Famili A — Non-Linear Ensemble-Based Methods (with Imbalanced Handling)**
   - **Famili B — Tuned Support Vector Machines & Regressors (SVM & SVR)**
   - **Famili C — Non-Parametric Methods (Non-Tree: KNN, Splines-GAM, Kernel Ridge)**
   - **Famili D — Parametric Methods (ElasticNet Logit, Shrinkage-LDA, Regularized-QDA, RankGauss-GaussianNB)**
   - **Famili E — Non-Linear Deep Neural Tabular (PyTorch/Sklearn MLP with Weighted Loss)**
4. **G4 (Leak-Free Nested Super-Ensemble):** Membuktikan apakah penggabungan lintas-famili (*Meta-Stacking*, *Simplex AUC-Brier Blend*, dan *Non-Linear Meta-Stacker* secara **strictly nested in-fold**) melampaui model tunggal terbaik secara signifikan ($\Delta\text{CV} > 2 \times \text{SE}_{\text{bootstrap}}$) tanpa *second-order distillation leakage*.
5. **G5 (Zero-Submission Compliance):** Seluruh eksekusi berjalan di Kaggle Cloud Private Kernel dengan **0 kuota submission terpakai**, menghasilkan artefak `.parquet` tervalidasi penuh untuk keputusan berbasis bukti.

### 1.2 Input (I) — Data, Batasan, & Invarian Anti-Leakage
- **Data Latih:** `45.000` baris (`X1`–`X11` + 19 fitur domain terkurasi = **30 fitur**, target biner `Y`, $\pi = 0.18671$).
- **Data Uji:** `5.000` baris (`ID 45001`–`50000`, tanpa label — hanya digunakan untuk inferensi prediksi & audit stabilitas, **TIDAK PERNAH** menyentuh fitting atau label!).
- **Invarian Fold Identik (Perbaikan C2):** Menggunakan lipatan 5-Fold Stratified CV bit-identik dengan [`data/cv_folds.parquet`](../data/cv_folds.parquet) (`seed = 1581`, SHA-256 `feb32c5146ef34de`: Fold 1=9001, 2=9001, 3=9000, 4=8999, 5=8999; positive rate $18.67\% \pm 0.01\%$).
- **Invarian Anti-Leakage Mutlak:**
  1. Kolom `ID` dihapus di baris pertama pipeline (`assert "ID" not in features`).
  2. Seluruh *scaler*, *RankGauss QuantileTransformer*, *PCA*, *SMOTE/Borderline-SMOTE/SMOTE-Tomek/EasyEnsemble*, *Nystroem landmark*, *Platt/Isotonic calibrator*, *threshold optimizer*, dan *meta-stacker* WAJIB di-fit **eksklusif pada `tr_mask`** di setiap fold.
  3. **Hard Ban pada Second-Order Leakage:** Tidak ada model Student/Meta yang boleh dilatih menggunakan OOF dari base model yang fold pelatihannya menyentuh `va_mask`.

---

## 2. Zoom-In Teknis: Solusi Matematis atas 4 Locus Kritis

### Locus 1 — Mengapa SVM & SVR Gagal pada Uji Coba Awal & Cara Memperbaikinya
Pada uji coba awal (`scratch/test_svm.R`), SVM hanya mencapai AUC `0.675–0.752` karena dua kesalahan geometris:
1. **Distorsi Euklidian akibat Ekor Berat (*Heavy-Tailed Skew*):** Fitur moneter (`X9` maks `504.100`, `monetary_polarity` hingga $10^8$, 33% bernilai 0) membuat jarak kernel RBF $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$ didominasi oleh sedikit outlier ber-z-score $> 20\sigma$.
   - **Solusi PRD v4.1:** Pipeline **Dual-Geometry Preprocessing**. Untuk SVM, SVR, KNN, Neural, dan Parametrik, wajib menerapkan **In-Fold `QuantileTransformer(output_distribution='normal', subsample=30000)` (RankGauss)** dilanjutkan `StandardScaler()` (dan `clip(-5, 5)`). Ini memetakan setiap fitur kontinu menjadi distribusi Gaussian standar terikat sehingga jarak RBF & margin linear menjadi simetris dan informatif!
2. **Skalabilitas $\mathcal{O}(N^2\text{--}N^3)$ & Bias Kelas Timpang pada Kernel RBF:**
   - **Solusi PRD v4.1 (Dua Arsitektur Saling Melengkapi):**
     - **Arsitektur 1 (Full-Data Nystroem RBF Kernel Approximation):** Memetakan seluruh 36.000 data latih per fold ke $m = 1.200$ dimensi ruang fitur RBF via **Nystroem Method** ($K \approx K_{nm} K_{mm}^{-1/2}$), lalu menyelesaikan primal dual secara presisi dengan `LinearSVC(class_weight='balanced')` + Platt Calibration (untuk SVM) serta `LinearSVR` / `Ridge` (untuk SVR), dengan **tuning grid $(C, \gamma, \epsilon)$ in-fold**!
     - **Arsitektur 2 (Exact RBF-Kernel Balanced-Bagged Ensemble — `SVC` & `SVR`):** Melatih $B = 5$ model exact RBF `SVC` dan $B = 5$ model exact RBF `SVR` per fold, masing-masing pada subsample **seimbang 1:1** (seluruh/subset minoritas + subsample acak mayoritas, $N_{\text{bag}} \approx 6.000$ baris). Kompleksitas turun $> 36\times$, keseimbangan kelas terjaga alami $50\% : 50\%$, dan varians turun $1/\sqrt{B}$!

### Locus 2 — Cara Kerja Matematis SVR (*Support Vector Regression*) untuk Klasifikasi Timpang
Mengapa menambahkan **SVR** di samping **SVM** dan pohon?
- SVM meminimalkan *hinge loss* biner $\max(0, 1 - y_i f(\mathbf{x}_i))$ untuk $y_i \in \{-1, +1\}$.
- **SVR** meminimalkan **$\epsilon$-insensitive tube loss**:
  $$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^n \max\big(0, |y_i - f(\mathbf{x}_i)| - \epsilon\big)$$
- Pada target $y_i \in \{0, 1\}$ (dengan beban sampel seimbang *sample_weight* atau balanced bagging), SVR mengabaikan kesalahan kecil $|y_i - f(\mathbf{x}_i)| \le \epsilon$ (misal $\epsilon \in \{0.05, 0.10, 0.15\}$), sehingga **jauh lebih kebal terhadap *label noise* di zona abu-abu** dibanding MSE/Log-Loss! Output kontinu $\hat{f}_{\text{SVR}}(\mathbf{x}) \in \mathbb{R}$ kemudian dikalibrasi secara monotonik ke probabilitas $[0, 1]$ melalui **In-Fold Platt Logistic Calibration** agar dapat digabungkan secara mulus di Meta-Stacker.

### Locus 3 — Matriks 6 Strategi Penanganan Imbalanced Data & Koreksi Prior-Shift Bayes
Dalam `EXP_017`, kita melakukan **Ablation Study Terkontrol** (menggunakan backbone LightGBM & XGBoost identik) terhadap 6 metode *imbalanced handling* murni in-fold:
1. **R1 — Natural Prior (Baseline):** Distribusi asli ($18.67\%$ positif), optimasi threshold *post-hoc*.
2. **R2 — Exact Cost-Sensitive Weighting:** `scale_pos_weight` $= N_0 / N_1 \approx 4.3559$ (atau `class_weight='balanced'`).
3. **R3 — In-Fold SMOTE:** Sintesis interpolasi linear $k=5$ tetangga minoritas hingga rasio $1 : 2$ (atau $1 : 1$, dituning in-fold).
4. **R4 — In-Fold Borderline-SMOTE:** Hanya mensintesis sampel minoritas yang berada di zona batas *DANGER* (memiliki mayoritas di antara $k$ tetangganya).
5. **R5 — In-Fold SMOTE + Tomek Links (Hybrid Over+Under):** Oversampling minoritas dilanjutkan penghapusan pasangan *mutual nearest-neighbor* beda kelas (Tomek Links) pada kelas mayoritas untuk membersihkan tumpang tindih batas.
6. **R6 — EasyEnsemble (Balanced 1:1 Multi-Bagging):** Melatih $M = 10$ estimator independen; setiap estimator menggunakan **100% kelas minoritas** ($6.722$ baris/fold) dipasangkan dengan sampel acak tanpa pengembalian **kelas mayoritas berukuran sama** ($6.722$ baris/fold, rasio $1:1$), lalu merata-ratakan probabilitasnya. Tidak ada informasi kelas mayoritas yang terbuang dan tidak ada data sintetis buatan!

**Koreksi Matematis Wajib (*Bayes Prior-Shift Recalibration*):**
Setiap model yang dilatih pada distribusi seimbang $\pi' = 0.50$ (Cost-Sensitive, SMOTE, EasyEnsemble, Balanced Bagged SVM/SVR) menghasilkan probabilitas terdistorsi $q(\mathbf{x})$. Sebelum digabung dalam probabilitas meta-ensemble atau dihitung Brier Score-nya, probabilitas WAJIB dikembalikan ke skala prior populasi $\pi = 0.18671$ melalui koreksi rasio *odds* eksak (Elkan, 2001):
$$\text{logit}\big(p_{\text{cal}}(\mathbf{x})\big) = \text{logit}\big(q(\mathbf{x})\big) - \ln\left(\frac{\pi' / (1 - \pi')}{\pi / (1 - \pi)}\right)$$

### Locus 4 — Arsitektur Lengkap 5 Makro-Famili (19 Base Models + 3 Nested Meta-Ensembles)

| Makro-Famili | ID Model | Algoritma & Strategi Imbalanced | Preprocessing | Hyperparameter Tuning |
| :--- | :--- | :--- | :--- | :--- |
| **A. Non-Linear Ensemble (Imbalanced)** | `A1_LGB_Natural` | LightGBM (Natural Prior) | Raw + 30 FE | Multi-config CV tuning |
| | `A2_LGB_CostSens` | LightGBM (`scale_pos_weight = 4.356`) | Raw + 30 FE | Tuned `num_leaves`, `min_child`, `reg` |
| | `A3_LGB_SMOTE` | LightGBM + In-Fold SMOTE | Raw + 30 FE | Tuned ratio + L2 reg |
| | `A4_LGB_BorderSMOTE` | LightGBM + In-Fold Borderline-SMOTE | Raw + 30 FE | Danger-zone $k=5$ |
| | `A5_LGB_SMOTETomek` | LightGBM + In-Fold SMOTE-Tomek | Raw + 30 FE | Hybrid over+under |
| | `A6_LGB_EasyEns` | EasyEnsemble LightGBM (10× Balanced 1:1 Bags) | Raw + 30 FE | 10 balanced bags/fold |
| | `A7_XGB_CostSens` | XGBoost Hist (`scale_pos_weight` + `max_depth=5`) | Raw + 30 FE | Regularized depth-wise |
| | `A8_XGB_EasyEns` | EasyEnsemble XGBoost (8× Balanced 1:1 Bags) | Raw + 30 FE | 8 balanced bags/fold |
| | `A9_CatBoost_Bal` | CatBoost Oblivious Trees (`auto_class_weights='Balanced'`) | Raw + 30 FE | Symmetric depth=6 |
| | `A10_BalancedRF_ET` | Balanced ExtraTrees + Balanced Random Forest (`balanced_subsample`) | Raw + 30 FE | `min_samples_leaf`, `max_features` |
| | `A11_HistGB_Bal` | Sklearn HistGradientBoosting (`class_weight='balanced'`) | Raw + 30 FE | L2 + monotonic binning |
| **B. Tuned SVM & SVR** | `B1_LinearSVM_Tuned` | Tuned `LinearSVC` (`class_weight='balanced'`) + Platt Cal | RankGauss + Std | Grid $C \in \{0.005, 0.05, 0.5, 2.0\}$ |
| | `B2_Nystroem_RBF_SVM` | Tuned Nystroem RBF ($m=1200$) + `LinearSVC` (`balanced`) + Platt | RankGauss + Std | Grid $(\gamma, C)$ in-fold |
| | `B3_Bagged_RBF_SVC` | Exact RBF-Kernel `SVC` (5× Balanced 1:1 Bags, tuned $C, \gamma$) | RankGauss + Std | Exact dual RBF support vectors |
| | `B4_Nystroem_RBF_SVR` | Tuned Nystroem RBF ($m=1200$) + `LinearSVR` (weighted) + Platt | RankGauss + Std | Grid $(\gamma, C, \epsilon)$ in-fold |
| | `B5_Bagged_RBF_SVR` | Exact RBF-Kernel `SVR` (5× Balanced 1:1 Bags, tuned $C, \gamma, \epsilon$) + Platt | RankGauss + Std | $\epsilon$-insensitive tube loss |
| **C. Non-Parametric (Non-Tree)** | `C1_KNN_MultiScale` | Distance-Weighted KNN ($k=45$ & $k=120$, Cosine+Euclidean blend) | RankGauss + Std | Multi-scale manifold voting |
| | `C2_Spline_GAM_Bal` | Natural Cubic Splines (`SplineTransformer`) + L2 Logit (`balanced`) | RankGauss + Splines | Tuned knots + L2 penalty |
| | `C3_KernelRidge_RBF` | Nystroem RBF Kernel Ridge Classifier (weighted) + Platt | RankGauss + Std | Tuned $(\gamma, \alpha)$ |
| **D. Parametric** | `D1_ElasticNet_Bal` | ElasticNet Logistic (`class_weight='balanced'`) + Top Interactions | RankGauss + Inter | Tuned $C$ & `l1_ratio` |
| | `D2_Shrinkage_LDA` | Linear Discriminant Analysis (Ledoit-Wolf `shrinkage='auto'`) | RankGauss + Std | Analytical covariance shrinkage |
| | `D3_Reg_QDA` | Regularized Quadratic Discriminant Analysis (tuned `reg_param`) | RankGauss + Std | Grid `reg_param` $\in \{0.05, 0.2, 0.5, 0.8\}$ |
| | `D4_RankGauss_GNB` | Gaussian Naive Bayes pada fitur RankGauss (tuned `var_smoothing`) | RankGauss + Std | Exact Gaussian assumption met! |
| **E. Non-Linear Neural** | `E1_TabMLP_Focal` | Deep Residual Tabular MLP (LayerNorm + SiLU + Dropout + Focal/Weighted BCE) | RankGauss + Std | Cosine annealing + early stop |

*(Catatan: Seluruh 24 base learners dievaluasi pada 5-Fold Stratified CV yang identik, lalu dipasangkan ke **3 Leak-Free Nested Meta-Ensembles**: `ENS_1_Nested_NonNeg_Logit_Stack`, `ENS_2_Nested_Simplex_AUC_Brier`, dan `ENS_3_Nested_Rank_HillClimb_Meta`!)*

---

## 3. Perubahan dari Draft v4.0 ke Revised v4.1 (Changelog Pra-Eksekusi)

1. **Penambahan Exact Balanced-Bagged RBF-SVC & RBF-SVR (`B3`, `B5`):** Pada Draft v4.0 hanya direncanakan Nystroem approximation; pasca-kritik ditambahkan Exact RBF Kernel via 5× Balanced 1:1 Bagging agar support vectors sejati ikut terukur tanpa *timeout* $\mathcal{O}(N^3)$.
2. **Penambahan Bayes Prior-Shift Recalibration:** Wajib mengoreksi log-odds seluruh model *imbalanced-resampled* ke prior $\pi = 0.18671$ sebelum Brier Score & Meta-Stacking dihitung.
3. **Penambahan `EasyEnsemble` (`A6`, `A8`) & `HistGB` (`A11`):** Karena EasyEnsemble secara teoretis menghindari artefak interpolasi sintetis SMOTE pada fitur biner/zero-inflated (`X8 == 0`, `X9 == 0`).
4. **Penambahan Nested-CV Anti-Leakage Enforcement pada Meta-Learner:** Bobot ensemble & kalibrator Isotonic/Platt di-fit **murni pada `tr_mask`** di setiap lipatan (bukan global di atas 45.000 baris).
5. **Penambahan Multi-Regime Evaluation + Paired Bootstrap SE:** Mengukur signifikansi $\Delta\text{AUC}$ dan $\Delta\text{BA}$ terhadap baseline `EXP_001` & `EXP_014` secara ketat ($\Delta > 2\,\text{SE}$).
