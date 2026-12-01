# PRD v6.0 (Master SOTA Pre-Execution Specification — Python GPU/CPU)
## TabPFN v2 + TabM + RealMLP + CatBoost/XGB/LGB + SVM/SVR + Non-Parametric/Parametric dengan Matriks Penanganan Imbalanced Lengkap & Protokol TabArena (`T+E`)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **6.0 — SOTA Literature-Backed Master PRD (Python GPU/CPU Accelerated)** |
| **Status** | **FINAL PRE-EXECUTION BLUEPRINT — BELUM DIEKSEKUSI** *(Menunggu persetujuan pengguna)* |
| **Tanggal** | 25 November 2026 (H-3,5 menuju deadline 28 Nov 2026 pukul 23:59 WIB) |
| **Tim Peneliti** | `pecutAI` — Praktikum Sains Data (`STA1581`), IPB University |
| **Engine Komputasi** | **Pure Python (`3.10–3.12`) Auto-Detect GPU (CUDA P100/T4/T4×2) & Multi-Core CPU** — berjalan cepat di **Lokal** maupun **Kaggle Cloud Private Kernel (NON-SUBMISSION)** |
| **Jembatan Akademik `STA1581`** | Artefak `.parquet` dibaca langsung oleh skrip R / RMarkdown (`.Rmd -> .html`) untuk memenuhi format laporan kuliah tanpa mengorbankan kecepatan komputasi Python GPU |
| **Dokumen Pendamping** | **PRD Eksekusi Final:** [`PRD_v6_FINAL_EXECUTION_PYTHON_GPU_CPU.md`](PRD_v6_FINAL_EXECUTION_PYTHON_GPU_CPU.md) \| **PRD Evaluasi Final:** [`PRD_v6_FINAL_EVALUATION_FRAMEWORK.md`](PRD_v6_FINAL_EVALUATION_FRAMEWORK.md) |
| **Invarian Mutlak** | 100% Apache Parquet (`.parquet`), Zero CSV, Bit-Exact Folds (`feb32c5146ef34de`), Zero One-Shot Models, Zero Second-Order Leakage, Zero Autonomous Submission |

---

## 1. Sintesis Literatur State-of-the-Art (2022–2026) untuk Setiap Kombinasi

Sebelum menetapkan arsitektur dan ruang *hyperparameter*, berikut adalah bukti empiris dari literatur ilmiah terkini yang menjadi landasan langsung seluruh keputusan desain PRD v6.0:

### 1.1 Tabular Foundation Models — **TabPFN v2 / v2.5** (*Hollmann et al., Nature 2025*)
- **Temuan SOTA:** TabPFN v2 adalah *Prior-Data Fitted Transformer* yang dilatih secara meta-learning pada jutaan *Structural Causal Models (SCM)* sintetis dan secara konsisten menduduki peringkat teratas *TabArena* pada dataset tabular kecil–menengah ($N \le 10.000$ untuk v2; hingga $50.000$ baris pada v2.5 dengan GPU & `ignore_pretraining_limits=True`).
- **Skalabilitas ke $N_{\text{train/fold}} = 36.000$ baris (SOTA Kaggle 2025–2026):**
  - *Single full-context forward pass* 36k baris rawan OOM VRAM pada GPU 16 GB atau melebihi distribusi *pretraining* 10k.
  - **Solusi SOTA Literature (`tabpfn-extensions` / Bagged & Stratified Context Ensembling):** Membentuk ensemble `8–16` konteks *stratified* atau *balanced 1:1* berukuran `6.000–10.000` baris/bag (`RandomForestTabPFNClassifier` / `BaggedTabPFNClassifier`) di GPU, ditambah uji `ignore_pretraining_limits=True` (bila v2.5 tersedia dan muat VRAM).
- **Parameter Kunci TabPFN yang WAJIB Dituning (Bukan Default!):**
  - `n_estimators` $\in \{8, 16, 32\}$ (jumlah permutasi fitur & preprocessing internal),
  - `softmax_temperature` $\in \{0.65, 0.80, 0.90, 1.00, 1.15\}$ (tajam/halusnya kalibrasi logit),
  - `balance_probabilities` $\in \{\text{True, False}\}$ (penyesuaian prior internal untuk *imbalanced data*!),
  - `average_before_softmax` $\in \{\text{True, False}\}$,
  - `subsample_size` $\in \{6000, 10000\}$ & rasio kelas konteks (`natural 18.67%` vs `balanced 50%` + Bayes Prior-Shift),
  - Opsional *Gradient Fine-Tuning* (`lr` $\in [3\times 10^{-5}, 1\times 10^{-4}]$, 10–20 epoch, early stopping pada inner val loss) atau `AutoTabPFNClassifier` (*post-hoc ensembling*).

### 1.2 Benchmark Tabular Modern — **TabArena (*NeurIPS 2025*)**, **TabM (*ICLR 2025*)**, & **RealMLP (*NeurIPS 2024*)**
- **TabArena Core Discovery (`T` vs `T+E` Regime):**
  > Menggabungkan **kumpulan top-$K$ konfigurasi hyperparameter** hasil tuning dari satu famili model (**`Model (T+E)`** via *Caruana Greedy Ensemble Selection*) secara konsisten **mengalahkan pemilihan hanya 1 konfigurasi terbaik (`Model (T)`)** di hampir semua famili model (CatBoost, LightGBM, XGBoost, TabM, RealMLP)!
- **TabM (*Gorishniy et al., ICLR 2025*):** Menggantikan *FT-Transformer* & *TabR* yang lambat dengan **Parameter-Efficient BatchEnsemble MLP** (k=16–32 sub-model berbagi bobot + faktor skala multiplikatif ringan + *Piecewise Linear Numerical Embeddings (PLE)*). Jauh lebih cepat di GPU dan setara/mengungguli GBDT!
- **RealMLP (*Holzmüller et al., NeurIPS 2024*, `pytabkit`):** MLP tabular termodern dengan *scaling* khusus, *parametric activation*, *label smoothing*, dan *cosine schedule* yang meta-tuned pada 118 dataset.

### 1.3 Penanganan *Imbalanced Data* Modern (*Elor & Averbuch-Elor 2022*; *van den Goorbergh et al., JAMIA 2022*; *CLIMB Benchmark 2024–2025*; *Liu et al. EasyEnsemble/BalanceCascade*; *Chawla et al. SMOTE-NC*; *Elkan 2001*)
- **Sintesis Kritis Literatur (Selaras 100% dengan Bukti Empiris `EXP_017` Kita!):**
  1. **Untuk GBDT Kuat (CatBoost, XGBoost, LightGBM) & TabPFN:** *Blind SMOTE/ROS/RUS* sering merusak kalibrasi probabilitas (Brier/LogLoss anjlok) dan menciptakan batas keputusan bergerigi pada fitur *zero-inflated*. **Metode SOTA yang paling konsisten menang:**
     - **Natural Prior + Decoupled Post-Hoc Thresholding**,
     - **Algorithm/Cost-Level Tuning:** `scale_pos_weight` (grid halus termasuk $\sqrt{N_0/N_1} \approx 2.09$, plus `max_delta_step` pada XGBoost), CatBoost `auto_class_weights ∈ {None, SqrtBalanced, Balanced}` & **Native Focal Loss**,
     - **Ensemble-Level Undersampling:** **`EasyEnsemble`** (10× multi-bag RUS tanpa kehilangan informasi mayoritas & tanpa data sintetis — **terbukti #1 di `EXP_017`!**) & **`BalanceCascade`** (*iterative hard-negative mining*),
     - **Neighborhood Boundary Cleaning:** `Tomek Links` / `ENN` lebih aman dibanding oversampling agresif (*CLIMB Benchmark*).
  2. **Untuk Model Berbasis Margin / Jarak / Neural (SVM, SVR, Logistic, MLP):** Penanganan imbalanced eksplisit (`class_weight`, `sample_weight`, `SMOTE-NC`, `ROS`, `Focal Loss`, balanced mini-batch) **sangat krusial** karena margin SVM dan gradien MLP standar runtuh ke kelas mayoritas.
  3. **Perbaikan Geometris `SMOTE-NC` untuk Data Campuran:** Wajib memakai penalti jarak kategori $\text{median}(\text{SD}_{\text{kontinu}})$, *majority-vote* untuk fitur biner/diskrit, dan *stratum-lock* (`X8==0` vs `X8>0`) agar tidak menciptakan pelanggan sintetis "hantu".
  4. **Koreksi Kalibrasi Wajib (*CalArena 2025* & *Elkan 2001*):** Setiap model hasil *resampling* atau *cost-weighting* **WAJIB** diuji kalibrasinya melalui **Exact Bayes Prior-Shift**, **Temperature Scaling**, **Beta Calibration**, dan **Segmented Calibration (`X8==0` vs `X8>0`)** (menghindari unconstrained Isotonic yang rawan overfit menurut *CalArena 2025*).

### 1.4 SOTA Tuning GBDT (CatBoost, XGBoost, LightGBM) & SVM/SVR
- **CatBoost SOTA:** Kombinasi **`boosting_type='Ordered'`** (menghilangkan *prediction shift* pada kelas minoritas), **`grow_policy ∈ {SymmetricTree, Lossguide, Depthwise}`**, **`bootstrap_type='MVS'`** (*Minimum Variance Sampling*), **`border_count ∈ {64, 128, 254}`**, **Native `cat_features` (`round(3*X10)`, `round(3*X11)`, kuantil `X9`)**, dan **`Focal:alpha=...;gamma=...`**.
- **XGBoost SOTA:** `tree_method='hist'` (`device='cuda'` GPU / CPU), `grow_policy ∈ {depthwise, lossguide}`, `max_delta_step ∈ {0, 1, 3, 5}` (stabilizer imbalanced resmi), `scale_pos_weight ∈ [1.0, 5.5]`, `min_child_weight`, `colsample_bytree`, `reg_alpha`, `reg_lambda`.
- **LightGBM SOTA:** `num_leaves`, `min_child_samples`, `extra_trees ∈ {False, True}` (*Randomized Split GBDT*), `scale_pos_weight` / `Focal`, `feature_fraction`, `bagging_fraction`.
- **SVM & SVR SOTA pada Tabular:** Wajib **In-Fold QuantileTransformer (RankGauss) + StandardScaler**, Multi-Gamma Nystroem RBF (`n_components ∈ {1000, 1800}`, primal `dual=False`) + Exact Balanced-Bagged RBF-SVC & RBF-SVR ($\epsilon$-insensitive tube loss tahan *label noise* — terbukti mengalahkan SVC pada `EXP_017`!).

---

## 2. Kerangka GIPO & Arsitektur 6 Makro-Famili (`EXP_020` Master Suite)

### 2.1 Goals (G)
1. **G1 (SOTA Foundation + DL + GBDT + Kernel + Non-Param + Param Fusion):** Menyatukan **6 Makro-Famili Matematis Ortogonal** dalam satu pipeline **Pure Python GPU/CPU** berkecepatan tinggi pada lipatan CV bit-identik `feb32c5146ef34de`:
   - **Famili 1 — Tabular Foundation Models:** **TabPFN v2** (3 rezim ter-tuning: *Stratified Context Bagging*, *Balanced Context EasyEnsemble*, *Tuned Temperature/Balance + Fine-Tuned/Auto*).
   - **Famili 2 — Modern Tabular Deep Learning (SOTA 2024–2025):** **TabM** (*BatchEnsemble + PLE*, ICLR 2025), **RealMLP** (*pytabkit*, NeurIPS 2024), & **Tuned Residual TabMLP-Focal**.
   - **Famili 3 — CatBoost Deep Tuning Suite (6 Variasi):** `CB1_NativeCat_Ordered`, `CB2_Symmetric_Optuna`, `CB3_Lossguide_MVS`, `CB4_Depthwise_Tuned`, `CB5_FocalLoss_Tuned`, `CB6_EasyEnsemble_Tuned`.
   - **Famili 4 — XGBoost, LightGBM, HistGB & Tree Bagging + Matriks Imbalanced Lengkap:** `Natural`, `scale_pos_weight`+`max_delta_step`, `Penalty Cost`, `Focal`, `Effective Number`, `EasyEnsemble`, `BalanceCascade`, `ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-NC+ENN`, `BalancedRF`, `BalancedET`.
   - **Famili 5 — Tuned SVM & SVR (Multi-Gamma Nystroem + Exact Balanced-Bagged):** `LinearSVM_Tuned`, `MultiGamma_Nystroem_RBF_SVM`, `MultiGamma_Nystroem_RBF_SVR`, `Exact_Bagged_RBF_SVC`, `Exact_Bagged_RBF_SVR` (diuji dengan `class_weight`/`sample_weight` & `SMOTE-NC`/`ROS`).
   - **Famili 6 — Tuned Non-Parametric & Parametric:** `Spline_GAM_Tuned`, `KernelRidge_RBF_Tuned`, `KNN_MultiScale_Tuned`, `ElasticNet_Inter_Tuned`, `Shrinkage_LDA_Tuned`, `Platt_RegQDA_Tuned`, `Platt_RankGauss_GNB_Tuned`.
2. **G2 (TabArena `T+E` Post-Hoc Ensembling + CalArena Multi-Calibrator):** Tidak membuang konfigurasi Optuna ke-2 s.d. ke-4 — seluruh *Top-K* konfigurasi ter-tuning dimasukkan ke **Strictly Nested Caruana Ensemble Selection + Nested Non-Negative Logit Stacker**, diikuti perbandingan 4 kalibrator (*None/Bayes-Shift* vs *Temperature* vs *Beta Calibration* vs *Segmented `X8==0`/`X8>0`*).
3. **G3 (Target Kuantitatif & Dominasi 70% Private LB):**
   - Melampaui benchmark bebas-leakage `EXP_017 ENS_1` (`OOF AUC = 0.77706`, `Nested BA = 0.70916`, `Brier = 0.12687`) sebesar **$\Delta > +2\,\text{SE}$** (target **OOF AUC $\ge 0.780+$**, **Nested BA $\ge 0.713\text{--}0.720+$**, **Brier $< 0.1260$**).
   - Menutup jurang strategi 30% Public vs 70% Private (`0.538` vs `0.700–0.815`) melalui **Gate Diagnostik Fase 1** + **Portofolio 2 Final Submissions Manual** (*Slot #1 Attack* + *Slot #2 Private 70% Minimax Shield*).

---

## 3. Matriks Lengkap: FE v6 + 4-Gate Nested Feature Selection + Penanganan Imbalanced + Ruang Tuning SOTA (*Zero One-Shot!*)

### 3.1 Feature Engineering v6 (60+ Fitur) & 4-Gate Nested Feature Selection
- **Kelompok Fitur (`ID` wajib dihapus):**
  - `F0`: 11 fitur mentah `X1`–`X11`.
  - `F1`: Hitungan 3-bulanan eksak (`n_rec_3m = round(3*X10)`, `n_reg_3m = round(3*X11)`, galat pembulatan, + `cat_rec_3m`, `cat_reg_3m` untuk CatBoost & TabPFN!).
  - `F2`–`F3`: Ekonomi perbankan (`total_arpu`, `avg_ticket`, `monetary_polarity`, `hhi_spend_concentration`, `workhour_voice_rev`, `offnet_call_mins`, `rev_per_mb`, `cross_operator_rev`).
  - `F4`–`F5`: Flag *zero-inflation* & nol palsu (`is_zero_data`, `flag_free_data`, `flag_false_zero_call_freq`, `flag_false_zero_call_dur`, `flag_vip_banking`, `seg_atm_profile`, `cat_X9_q10`, `cat_segment_combo`) + interaksi non-linier top-driver.
  - `F6`–`F7` (**Strictly Nested Inner-Fold!**): Empirical Bayes Smoothed OOF Target Encoding ($m=50$) + Prototype Centroid Distances & Inner-OOF KNN Target Density ($k \in \{30, 100\}$).
- **4-Gate Nested Selection:** Variance/Collinearity (`FS-1`) $\to$ OOF Permutation Importance (`FS-2`) $\to$ 30–50× Null-Importance Boruta (`FS-3`) $\to$ Group Ablation $\Delta > 1\text{--}2\,\text{SE}$ (`FS-4`) $\to$ menghasilkan **4 Family-Specific Views**:
  1. `FS_TabPFN` (maks 30–40 fitur bersih paling informatif — TabPFN paling tajam pada dimensi padat rendah-noise!),
  2. `FS_CatBoost` (numerik + native `cat_features`),
  3. `FS_GBDT_Trees` (subset pohon optimal),
  4. `FS_Kernel_DL_Param` (In-Fold RankGauss + StandardScaler, rendah kolinearitas $|\rho| < 0.85$).

### 3.2 Matriks Kombinasi Imbalanced Data $\times$ Famili Model (Semua Dituning — *Zero One-Shot!*)

| Strategi Imbalanced | Level | Mekanisme & Ruang Tuning In-Fold | Famili Target Utama |
| :--- | :---: | :--- | :--- |
| **`Natural` + Post-Hoc Threshold** | Kontrol | $\pi = 0.1867$, optimasi threshold Nested CV | Semua 6 Famili (baseline wajib) |
| **`ROS`** (*Random Over-Sampling*) | Data | Bootstrap minoritas (utuh *zero-inflation*!), `ratio ∈ {0.35, 0.50, 0.75, 1.0}` | XGB, LGB, CatBoost, SVM, TabM/MLP |
| **`RUS`** (*Random Under-Sampling*) | Data | Subsample mayoritas tunggal (ablation), `ratio ∈ {0.35, 0.50, 0.75, 1.0}` | XGB, LGB, SVM/SVR |
| **`SMOTE`** (RankGauss-space) | Data | $k$-NN di RankGauss, `k ∈ {3, 5, 7}`, `ratio ∈ {0.35, 0.50, 0.75, 1.0}` | XGB, LGB, SVM, MLP |
| **`SMOTE-NC`** (*Stratum-Locked*) | Data | Penalti median-SD kategori + *majority vote* diskrit + *stratum lock* `X8==0`/`X8>0`, `k ∈ {3,5,7}`, `ratio ∈ {0.35,0.50,0.75,1.0}` | CatBoost, XGB, LGB, SVM, RealMLP/TabM |
| **`Borderline-SMOTE` & `ADASYN`** | Data | Fokus minoritas zona batas (*DANGER*), metrik `SMOTE-NC`, `ratio ∈ {0.35, 0.55, 0.80}` | LGB, XGB, SVM |
| **`SMOTE-Tomek`, `SMOTE-NC+ENN`, `ROS+Tomek`, `Tomek/OSS`** | Data (Hybrid) | Oversampling + pembersihan batas mayoritas (*CLIMB SOTA cleaning*) | LGB, XGB, CatBoost |
| **`scale_pos_weight` + `max_delta_step`** | Model | `spw ∈ [1.0, 5.5]` (termasuk $\sqrt{4.356} \approx 2.09$); `max_delta_step ∈ {0, 1, 3, 5}` (XGBoost) | XGBoost, LightGBM |
| **`Penalty Cost` / `class_weight` / `SqrtBalanced`** | Model | CatBoost `auto_class_weights ∈ {None, SqrtBalanced, Balanced}` atau `[1, w_+]`; `SVM/SVR` `class_weight`/`sample_weight`; `RF/ET` `balanced_subsample`; `LDA` priors | CatBoost, SVM, SVR, RF/ET, Spline-GAM, ElasticNet, LDA |
| **`Focal Loss` & `Effective Number` & `Label Smoothing`** | Model | $\alpha \in [0.55, 0.85], \gamma \in [0.5, 2.5]$; Cui $\beta \in \{0.999, 0.9999\}$; $\epsilon_s \in \{0, 0.02, 0.05\}$ | CatBoost Focal, XGB/LGB Focal, TabM, RealMLP, ResTabMLP |
| **`TabPFN balance_probabilities` & Balanced Context Bags** | Foundation | `balance_probabilities ∈ {True, False}`, `softmax_temperature ∈ [0.65, 1.15]`, konteks natural vs balanced 1:1 (`6k–10k`/bag × `8–16` bags) | **TabPFN v2 / v2.5** |
| **`EasyEnsemble` & `BalanceCascade`** | Ensemble | $M \in \{8, 10, 12\}$ Multi-Bag RUS (`bag_ratio ∈ {1.0, 1.5}`) & 4–6 tahap *iterative hard-negative mining* | CatBoost, XGB, LGB, Exact RBF-SVC/SVR, TabPFN |
| **Hybrid Data $\times$ Model** | Cross-Level | `SMOTE-NC` ringan (`0.40`) + `scale_pos_weight` moderat (`1.5`) + `max_delta_step=1` | XGBoost, LightGBM, CatBoost |

### 3.3 Ruang Hyperparameter Tuning SOTA per Famili (Optuna TPE / TabArena Spaces — *Zero One-Shot!*)
- **TabPFN v2:** `n_estimators ∈ {8, 16, 32}`, `softmax_temperature ∈ {0.65, 0.80, 0.90, 1.00, 1.15}`, `balance_probabilities ∈ {True, False}`, `average_before_softmax ∈ {True, False}`, `context_strategy ∈ {stratified_10k, balanced_1to1_10k, balanced_1to2_10k}`, `n_bags ∈ {6, 10, 16}` + opsional gradient fine-tuning (`lr ∈ [3e-5, 1e-4]`, 10–20 epoch).
- **TabM (ICLR 2025):** `k_ensemble ∈ {16, 32}`, `n_blocks ∈ {2, 3}`, `d_block ∈ {128, 256, 384}`, `dropout ∈ [0.10, 0.35]`, `ple_bins ∈ {16, 32, 48}`, `lr ∈ [5e-4, 3e-3]`, `weight_decay ∈ [1e-4, 1e-2]`, `loss ∈ {WeightedBCE, Focal}`.
- **RealMLP (NeurIPS 2024):** `hidden_sizes ∈ {(256,256,256), (384,384,384)}`, `p_drop ∈ [0.10, 0.35]`, `lr ∈ [1e-2, 8e-2]`, `wd ∈ [0.0, 3e-2]`, `ls_eps ∈ [0.0, 0.08]`, `val_metric_name='cross_entropy'` / `roc_auc`.
- **CatBoost (6 Variasi):** Lihat spesifikasi lengkap 6 ruang Optuna (`CB1`–`CB6`: `NativeCat Ordered`, `Symmetric`, `Lossguide+MVS`, `Depthwise`, `FocalLoss`, `EasyEnsemble`) dengan `30–60` trials per variasi dan simpan **Top-3 configs (`T+E`)**.
- **XGBoost & LightGBM:** Optuna 40–60 trials masing-masing pada ruang TabArena + `max_delta_step` / `extra_trees` + simpan **Top-3 configs (`T+E`)**.
- **SVM & SVR:** Multi-Gamma Nystroem (`n_components ∈ {1000, 1800}`, primal `dual=False`) + Exact Balanced-Bagged RBF-SVC/SVR, tuning `(C, gamma, epsilon, class_weight)` via Optuna/Grid in-fold.
- **Non-Parametric & Parametric:** `Spline_GAM` (`n_knots, degree, knots, C, pos_weight`), `KernelRidge` (`gamma, alpha`), `KNN` (`k, metric, weights`), `ElasticNet` (`C, l1_ratio, pos_weight`), `Shrinkage-LDA` (`shrinkage, priors`), `Reg-QDA` (`reg_param` + Platt), `RankGauss-GNB` (`var_smoothing` + Platt).
- **Meta-Ensemble (`T+E` Pool):** Nested tuning $\lambda_{\text{L2}}$, step Caruana, dan pemilihan kalibrator (*CalArena*: `Bayes-Shift` vs `Temperature` vs `Beta` vs `Segmented`).

---

## 4. Disiplin Nested Cross-Validation & Metrik 2-Lapis
- **Outer CV:** 5-Fold Stratified Bit-Exact (`data/cv_folds.parquet`, `seed=1581`, SHA-256 `feb32c5146ef34de`).
- **Inner CV:** 3-Fold Stratified di dalam setiap `tr_mask` (36.000 baris) untuk 100% FE `F6/F7`, 4-Gate FS, Resampling, Optuna Tuning, Kalibrasi, dan Pemilihan Threshold $t^*_k$.
- **Lapis 1 (Metrik Optimasi Tuning — *Threshold-Free*):**
  $$J_{\text{opt}} = \text{ROC-AUC} + 0.15 \cdot \text{PR-AUC} - 0.25 \cdot \text{Brier}$$
- **Lapis 2 (Metrik Kompetisi & Private 70%):** Strictly Nested-CV Balanced Accuracy ($\text{BA}_{\text{nested}}$ global & segmented), Multi-Regime Audit (`t*`, `18.67%`, `13.34%`, `12.86%`), 500× Paired Bootstrap ($\Delta > 2\,\text{SE}$), `ECE < 0.012`, `OOF-Test KS < 0.025`, 2.000× Monte-Carlo 30%/70% Private Risk (`VaR 5%`), dan Teacher-Sim Worst-Case BA $\ge 0.90$.
