# PRD v5.0 (Master Pre-Execution Strategy & Specification)
## CatBoost Deep Tuning, 4-Tier Imbalanced Engineering, FE v6 + Nested Feature Selection, Zero-One-Shot Tuning Policy & Private 70% Dominance (`EXP_018`–`EXP_019`)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **5.1 — Master Unified Pre-Execution PRD** (diperkaya Matriks Penanganan Imbalanced Lengkap: Data-Level `ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `ADASYN`, `Borderline-SMOTE`, `SMOTE-Tomek/ENN` + Model-Level Penalty Cost, `scale_pos_weight`, `max_delta_step`, `SqrtBalanced`, Focal Loss, EasyEnsemble & BalanceCascade) |
| **Status** | **DRAFT FINAL v5.1 SIAP REVIEW — BELUM DIEKSEKUSI** *(Menunggu persetujuan eksplisit pengguna)* |
| **Tanggal** | 25 November 2026 (H-3,5 menuju deadline 28 Nov 2026 pukul 23:59 WIB) |
| **Tim Peneliti** | `pecutAI` — Praktikum Sains Data (`STA1581`), IPB University |
| **Kompetisi** | `data-science-competition-2026` (Kaggle) — Public 30% (~1.500 baris) / Private 70% (~3.500 baris) |
| **Aturan Wajib** | 100% Apache Parquet (`.parquet`), Zero CSV, Orkestrasi R, Bit-Exact CV Folds (`feb32c5146ef34de`), **Zero One-Shot Models**, **Zero Autonomous Submission** |
| **PRD Pendahulu** | [`PRD.md`](PRD.md), [`PRD_v2.md`](PRD_v2.md), [`PRD_AUDIT_CRITIQUE_v1_to_v3.md`](PRD_AUDIT_CRITIQUE_v1_to_v3.md), [`PRD_v4_POST_EXECUTION_EVALUATION_EXP017.md`](PRD_v4_POST_EXECUTION_EVALUATION_EXP017.md) |

---

## 1. Kerangka GIPO (`Goals -> Input -> Process -> Output`)

### 1.1 Goals (G) — Sasaran Ilmiah & Kompetitif
1. **G1 (Mengungkap & Menutup Jurang `0.538` vs `0.700–0.815`):** Mengidentifikasi secara definitif akar penyebab skor pesaing (`AlphaAnalytics` `0.70026`, `DataAlchemists` `0.81501`) menggunakan maksimal **2 uji diagnostik terkendali** (Fase 1) tanpa membuang kuota untuk *overfitting* 30% Public LB.
2. **G2 (Eksploitasi Maksimum CatBoost — 6 Variasi Ter-Tuning):** Menguji seluruh dimensi unik CatBoost yang belum pernah tersentuh (*Native Categorical Ordered Target Statistics*, `Lossguide`, `Depthwise`, `MVS` bootstrap, `border_count` khusus *zero-inflation*, Native Focal Loss, dan CatBoost `EasyEnsemble`).
3. **G3 (4-Tier Imbalanced Data Engineering):** Melampaui ablasi `EXP_017` dengan menambahkan **BalanceCascade** (*iterative hard-negative mining*), **Segment-Aware Stratified SMOTE-NC / ADASYN** (mengatasi cacat interpolasi *zero-inflation* 32,6% pada `X8`/`X9`), **SMOTE-ENN**, **Class-Balanced Effective Number Weighting**, serta **Segmented Prior-Shift Calibration**.
4. **G4 (Feature Engineering v6 + Strictly Nested Feature Selection):** Membangun 60+ fitur domain/diskrit/interaksi/OOF-target/manifold dan menyaringnya melalui **4-Gate Nested In-Fold Feature Selection** untuk membentuk subset fitur optimal per famili model (*CatBoost*, *GBDT*, *Kernel/SVM/SVR/Parametric*).
5. **G5 (Kebijakan Mutlak `ZERO ONE-SHOT MODELS`):** **Tidak boleh ada satu pun model yang berjalan dengan parameter default/*one-shot***. Setiap base model dari 5 makro-famili WAJIB melalui *Inner-CV Hyperparameter Tuning* (Optuna TPE / Structured Grid) berbasis **Lapis-1 Metrik Threshold-Free (`ROC-AUC + PR-AUC - Brier`)**, lalu dievaluasi pada **Lapis-2 Metrik Kompetisi (`Strictly Nested-CV Balanced Accuracy`)**.
6. **G6 (Dominasi Private LB 70% + Kesiapan Akademis `STA1581`):** Mendorong OOF ROC-AUC bebas-leakage dari `0.77706` (`EXP_017`) ke **$\ge 0.780+$** dan Nested-CV BA dari `0.70916` ke **$\ge 0.713\text{--}0.720+$**, mengunci **Portofolio 2 Final Submissions manual** anti-*shake-down*, serta menghasilkan artefak siap kompilasi untuk Laporan HTML RMarkdown & Presentasi PDF.

### 1.2 Input (I) — Fakta Data, Rekam Jejak, & Invarian Kritis
- **Data:** `45.000` baris latih (`X1`–`X11`, target `Y` dengan prior $\pi = 0.18671$, rasio `1 : 4.3559`) dan `5.000` baris uji (`ID 45001`–`50000`; Public 30% $\approx 1.500$ baris / $\sim 280$ positif; Private 70% $\approx 3.500$ baris / $\sim 650$ positif).
- **Anomali Data Terverifikasi:**
  - `ID` data latih terurut 100% (`1–36598` kelas 0, `36599–45000` kelas 1) $\to$ **WAJIB dihapus**.
  - *Zero-inflation* ekstrem: `X8 = 0` sebesar **32,59%** (prior konversi $\approx 11\%$) vs `X8 > 0` (**67,41%**, prior konversi $\approx 22\%$).
  - Struktur rata-rata 3-bulanan: `X10` dan `X11` memiliki pecahan `.0/.3/.7` (`3 * X10` dan `3 * X11` adalah hitungan integer asli!).
  - Nol palsu akibat pembulatan: terdapat baris dengan `X3 = 0` padahal `X2 > 0`, atau `X9 = 0` padahal `X8 > 0`.
- **Benchmark Tertinggi Bebas-Leakage Saat Ini (`EXP_017`):**
  - `ENS_1_Nested_NonNeg_Logit_Stack`: **OOF AUC = `0.77706` ± `0.00446`** ($Z = +3.76$ vs baseline LightGBM), **Brier = `0.12687`**, **Nested BA = `0.70916`** (@37,53% pos), **BA@Prior = `0.66809`**, **BA@Vertex = `0.63933`**, **OOF-Test KS = `0.0115`**, **Teacher-Sim Worst-Case BA = `0.9061`**.
  - Peringatan Historis: Skor `0.78664` pada `EXP_014` terkonfirmasi cacat (*2nd-order OOF distillation leakage*, lihat [`PRD_AUDIT_CRITIQUE_v1_to_v3.md`](PRD_AUDIT_CRITIQUE_v1_to_v3.md)) dan **dilarang diulang**.

---

## 2. Diagnosis Forensik: 30% Public vs 70% Private & Jurang `0.538` vs `0.700–0.815`

### 2.1 Batas Teoretis Balanced Accuracy pada Label Nyata
Untuk kurva ROC binormal dengan $\text{AUC} = 0.777\text{--}0.785$, batas atas matematis Balanced Accuracy terhadap label nyata bising (`Y_true`) adalah:
$$\text{BA}_{\max}(Y_{\text{true}}) \approx \Phi\!\left(\frac{\Phi^{-1}(\text{AUC})}{\sqrt{2}}\right) \in [\mathbf{0.709},\ \mathbf{0.718}]$$
Skor `0.81501` (`DataAlchemists`) **mustahil** dicapai hanya dengan tuning standar terhadap label bising — melainkan hanya mungkin muncul dari salah satu (atau kombinasi) 4 mekanisme berikut:
1. **Rezim *Positive Rate* & Perubahan/Perbaikan Kunci Pasca-14 Nov:** Submit terakhir kita adalah **14 Nov** (`13.34%` pos $\to$ `0.52945`). Dua lonjakan lawan terjadi **24–25 Nov**: `0.70026` (identik dengan **BA Nested-Opt `0.70916` kita di 37,5%!**) dan `0.81501` (identik dengan **Teacher-Sim BA `0.822–0.832` kita terhadap model guru ensemble!**). Kita **belum pernah** menguji threshold Bayes-Optimal `~37.5%` sejak 7 Nov!
2. **Keselarasan Arsitektur & Threshold Guru (*Teacher-Ensemble Ground Truth*):** Penyelenggara menyatakan ground truth data uji adalah output model ensemble. Keselarasan distribusi prediksi + threshold terhadap guru langsung mendorong BA dari `~0.70` ke `0.81–0.95`.
3. **Risiko *Overfitting* / *Probing* pada 30% Public LB ($\text{SE}_{\text{pub}} \approx 0.013$ vs $\text{SE}_{\text{priv}} \approx 0.006$):** Tim yang menyetel terlalu agresif pada 30% (~1.500 baris, ~280 positif) rawan mengalami ***shake-down* drastis** pada 70% Private (~3.500 baris, ~650 positif).
4. **Sinyal Fitur Diskrit / Target Encoding / Interaksi yang Belum Masuk 30 FE:** Khususnya hitungan asli 3-bulanan `round(3*X10)`, `round(3*X11)` sebagai `cat_features` CatBoost dan *Out-Of-Fold KNN/Target Density*.

### 2.2 Aturan Pengambilan Keputusan Jalur (Gate 0-R — Maksimal 2 Kuota Diagnostik)
- **Uji D1 (Bayes-Optimal `~37.5%` pada `EXP_017 ENS_1`):** Jika skor melompat $\ge 0.65\text{--}0.80+$ $\implies$ **Jalur A (Kunci Selaras Data/Guru @ Bayes-Optimal)** terkonfirmasi!
- **Uji D2 (`EXP_017 ENS_1 @ Vertex 13.34%` vs `EXP_010`):** Memverifikasi apakah kunci berubah pasca-14 Nov sekaligus membandingkan langsung rezim `37.5%` vs `13.34%` pada model identik.
- *(Catatan: Kedua uji diagnostik di atas **TIDAK dieksekusi** sebelum ada persetujuan eksplisit tertulis dari pengguna.)*

---

## 3. Pilar Strategi Penanganan *Imbalanced Data* (Komprehensif: Data-Level, Model-Level, Ensemble-Level & Kalibrasi)

Berdasarkan temuan empiris `EXP_017` (di mana `EasyEnsemble 1:1` menang sebagai #1 single model `0.77643`, sementara SMOTE naif merusak AUC sebesar `-0.0047` akibat *zero-inflation* 32,6%), PRD v5.1 menetapkan **Matriks Penanganan Imbalanced 4-Lapis Lengkap** yang mencakup seluruh metode **Level Data** (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `ADASYN`, `Borderline-SMOTE`, `SMOTE-Tomek`, `SMOTE-ENN`, `Tomek/OSS`) dan **Level Model** (*Penalty Cost Matrix*, `scale_pos_weight` XGBoost/LightGBM/CatBoost, `max_delta_step`, `SqrtBalanced`, `Focal Loss`, `Effective Number Weighting`, `EasyEnsemble`, `BalanceCascade`).

> [!IMPORTANT]
> **Invarian Anti-Leakage & Zero-One-Shot pada Penanganan Imbalanced:**  
> 1. Seluruh *resampling* Level Data (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, dst.) **WAJIB dieksekusi 100% di dalam `tr_mask`** (tidak pernah menyentuh `va_mask`!).  
> 2. Rasio resampling (`sampling_ratio`) dan bobot penalti (`scale_pos_weight` / `class_weight` / `focal_alpha`) **WAJIB ikut dituning melalui Inner 3-Fold CV** (tidak dibiarkan *one-shot* pada angka tebakan tunggal!).

### 3.1 Penyelesaian Level Data (*Data-Level Resampling* — Strictly In-Fold)

| Kode | Metode Level Data | Mekanisme & Adaptasi Khusus Data Telko (`X8=0` 32,6% + Diskrit 3-Bulanan) | Ruang Tuning In-Fold |
| :---: | :--- | :--- | :--- |
| **D1** | **`ROS` (*Random Over-Sampling*)** | Duplikasi acak dengan pengembalian (*bootstrap*) sampel minoritas `Y=1`. **Keunggulan kritis:** 100% mempertahankan titik *zero-inflation* (`X8=0, X9=0`) dan nilai diskrit asli (`round(3*X10)`) tanpa fabrikasi titik sintetis! Risiko overfit duplikasi dikontrol oleh regularisasi `l2_leaf_reg` / `min_child_weight` yang dituning. | `sampling_ratio` $\in \{0.35, 0.50, 0.75, 1.00\}$ |
| **D2** | **`RUS` (*Random Under-Sampling*)** | Pengurangan acak kelas mayoritas `Y=0` tanpa pengembalian. Diuji dalam 2 bentuk: (a) **Single Tuned `RUS`** sebagai pembanding ablasi langsung, dan (b) **Multi-Bag `RUS` (`EasyEnsemble`)** agar tidak ada informasi kelas mayoritas yang terbuang! | `sampling_ratio` $\in \{0.35, 0.50, 0.75, 1.00\}$ |
| **D3** | **`SMOTE` (*Continuous RankGauss SMOTE*)** | Interpolasi linear $x_{\text{syn}} = x_i + u(x_j - x_i)$ dengan pencarian $k$-NN di ruang **RankGauss** (mencegah dominasi skala Rp `X9`). | `k_neighbors` $\in \{3, 5, 7\}$, `sampling_ratio` $\in \{0.35, 0.50, 0.75, 1.00\}$ |
| **D4** | **`SMOTE-NC` (*Nominal + Continuous SMOTE*)** | **Solusi khusus memperbaiki kegagalan SMOTE naif di `EXP_017`!** Memisahkan fitur kontinu vs nominal/diskrit (`is_zero_data`, `flag_free_data`, `flag_vip_banking`, `seg_atm_profile`, `seg_kiosk_profile`, `cat_rec_3m`, `cat_reg_3m`, `cat_X9_q10`): jarak kategori diberi penalti $\text{median}(\text{SD}_{\text{kontinu}})$, nilai kategori sintetis diambil lewat **majority vote** $k$-NN (tetap eksak diskrit, bukan `0.43`!), dan dikunci per stratum (`X8==0` vs `X8>0`). | `k_neighbors` $\in \{3, 5, 7\}$, `sampling_ratio` $\in \{0.35, 0.50, 0.75, 1.00\}$, `stratum_lock` $\in \{\text{True, False}\}$ |
| **D5** | **`Borderline-SMOTE` (v1/v2) & `ADASYN`** | Membangkitkan sampel minoritas secara adaptif hanya di zona perbatasan sulit (*DANGER* points / kepadatan mayoritas tinggi), memakai jarak campuran `SMOTE-NC`. | `k_neighbors` $\in \{5, 7\}$, `sampling_ratio` $\in \{0.35, 0.55, 0.80\}$ |
| **D6** | **Hybrid Over + Under (`SMOTE-Tomek`, `SMOTE-NC + ENN`, `ROS + Tomek`, `Tomek-Only / OSS`)** | Menggabungkan oversampling minoritas dengan pembersihan batas kelas mayoritas (menghapus pasangan *Tomek Links* atau mayoritas yang bertentangan dengan $k=3$ tetangga pada *Edited Nearest Neighbors* / *One-Sided Selection*). Di `EXP_017`, `SMOTE-Tomek` menyumbang **`6,47%` bobot komplementer** pada `ENS_1`! | `over_method` $\in \{\text{ROS, SMOTE, SMOTE-NC}\}$, `clean` $\in \{\text{Tomek, ENN}\}$, `ratio` $\in \{0.40, 0.60, 0.80\}$ |

### 3.2 Penyelesaian Level Model (*Algorithm / Penalty Cost Level* — Tanpa Mengubah Data Asli)

| Kode | Metode Level Model | Implementasi Eksak per Algoritma & Rumus Matematis | Ruang Tuning In-Fold |
| :---: | :--- | :--- | :--- |
| **M1** | **`scale_pos_weight` + `max_delta_step` (XGBoost / LightGBM)** | Memperbesar gradien & Hessian kelas minoritas sebesar $w_+$ langsung pada fungsi *loss* pohon. Khusus **XGBoost**, mengaktifkan **`max_delta_step`** (rekomendasi resmi XGBoost untuk data timpang!) guna membatasi langkah Newton per leaf agar probabilitas tidak meledak. | `scale_pos_weight` $\in \{1.0, 1.5, \sqrt{4.356}\approx 2.09, 3.0, 4.356, 5.5\}$; `max_delta_step` $\in \{0, 1, 3, 5\}$ |
| **M2** | **Penalty Cost Matrix & `class_weight` Asimetris** | Memasukkan biaya salah klasifikasi $C(\text{FN}) = c_{10} > C(\text{FP}) = c_{01}$: <br>• **CatBoost:** `auto_class_weights` $\in \{\text{None}, \text{SqrtBalanced}, \text{Balanced}\}$ atau `class_weights = [1.0, w_+]` <br>• **SVM & SVR:** `class_weight={0:1, 1:w_+}` (`LinearSVC`/`RBF-SVC`) & `sample_weight` asimetris (`RBF-SVR`/`KernelRidge`) <br>• **RF / ExtraTrees:** `class_weight` $\in \{\text{balanced}, \text{balanced\_subsample}, \{0:1, 1:w_+\}\}$ <br>• **ElasticNet / Spline-GAM / LDA:** `class_weight` & prior kelas `[0.5, 0.5]` vs empiris | `w_+` kontinu `[1.0..5.0]` atau grid `{1.0, 1.5, 2.09, 3.2, 4.356}` |
| **M3** | **Native & Custom Focal Loss + Effective Number Weighting + Label Smoothing** | • **Focal Loss:** $\mathcal{L}_{\text{focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ pada **CatBoost Native Focal**, **Custom Objective XGB/LGB Focal**, dan **PyTorch Residual TabMLP Focal** (menekan kontribusi gradien mayoritas mudah!) <br>• **Class-Balanced Effective Number (Cui et al., 2019):** $w_c = \frac{1-\beta}{1-\beta^{n_c}}$ <br>• **Label Smoothing:** $\tilde{y} = (1-\epsilon_s)y + 0.5\epsilon_s$ untuk mencegah *overconfidence* minoritas | `focal_alpha` `[0.55..0.85]`, `focal_gamma` `[0.5..2.5]`, `beta` `{0.999, 0.9999}`, `label_smooth` `{0.0, 0.02, 0.05}` |
| **M4** | **Ensemble-Level Imbalanced (`EasyEnsemble` & `BalanceCascade`)** | • **`EasyEnsemble` ($M=10$ bags `RUS`):** 100% minoritas dipasangkan dengan $M$ subsample mayoritas berbeda — **terbukti pemenang #1 single model `EXP_017` (`A8_XGB_EasyEns = 0.77643`)!** Diperluas ke **CatBoost**, **XGBoost**, **LightGBM**, **Exact RBF-SVC**, dan **Exact RBF-SVR**. <br>• **`BalanceCascade` (4–6 tahap):** *Iterative hard-negative mining* — membuang mayoritas mudah yang tertolak yakin di tahap $t-1$ agar tahap berikutnya fokus 100% pada sampel perbatasan tersulit! | `bag_ratio` $\in \{1.0, 1.5, 2.0\}$, `n_bags` $\in \{8, 10, 12\}$; `n_stages` $\in \{4, 5, 6\}$, `keep_frac` `[0.5..0.8]` |
| **M5** | **Hybrid Data-Level $\times$ Model-Level Synergy** | Menguji kombinasi terkontrol antara *resampling* ringan + penalti sedang (misal: `SMOTE-NC` rasio `0.40` + `XGB scale_pos_weight = 1.5, max_delta_step = 1`, atau `ROS` rasio `0.50` + `CatBoost Ordered` + `l2_leaf_reg` tinggi). | Dituning secara joint via Optuna TPE in-fold |

### 3.3 Lapis Kalibrasi & Thresholding Pasca-Penanganan Imbalanced (WAJIB!)
Setiap metode Level Data (`D1`–`D6`) dan Level Model (`M1`–`M5`) menggeser prior pelatihan dari $\pi = 0.18671$ menjadi $\pi' \ne \pi$. Oleh karena itu **WAJIB** dilakukan:
1. **Exact Bayes Prior-Shift Correction (Elkan, 2001):**
   $$\text{logit}\big(p_{\text{cal}}(\mathbf{x})\big) = \text{logit}\big(q(\mathbf{x})\big) - \ln\left(\frac{\pi' / (1 - \pi')}{\pi / (1 - \pi)}\right)$$
2. **In-Fold Platt / Temperature Calibration:** Wajib untuk model berbasis margin/loss non-log-loss (`SVM`, `SVR`, `Focal Loss`, `BalanceCascade`, `QDA`, `GNB`).
3. **Segmented Calibration (`X8 == 0` vs `X8 > 0`) + Strictly Nested-CV Threshold Optimization:** Memastikan probabilitas terkalibrasi presisi ($\bar{p} \approx 0.1867$, Brier Score minimal) sebelum digabung di Meta-Stacker dan dipotong untuk Balanced Accuracy!

---

## 4. Pilar *Feature Engineering* v6 (60+ Kandidat Fitur Terstruktur)

Seluruh transformasi berbasis distribusi atau label (`F6`, `F7`, RankGauss, Splines) **WAJIB di-fit 100% di dalam `tr_mask`** (bebas *data leakage*), dengan `ID` dipastikan tidak pernah ada (`assert "ID" not in features`):

| Kelompok | Nama & Formula Fitur | Hipotesis Domain & Target Famili |
| :---: | :--- | :--- |
| **F0 (Raw)** | `X1` s.d. `X11` (11 fitur dasar) | Sinyal dasar perilaku panggilan, SMS, data, isi ulang, mobilitas |
| **F1 (Exact 3-Month Discrete)** | `n_rec_3m = round(3*X10)`, `n_reg_3m = round(3*X11)`, `rec_frac_err = abs(3*X10 - round(3*X10))`, `reg_frac_err = abs(3*X11 - round(3*X11))`, **`cat_rec_3m`**, **`cat_reg_3m`** | Menghapus galat pembulatan `.0/.3/.7` dan membuka **CatBoost Native Categorical Ordered Target Statistics**! |
| **F2 (Banking Ticket & ARPU)** | `total_arpu = X2+X6+X9`, `avg_ticket = total_arpu/(X10+0.1)`, `data_rev_per_recharge`, `voice_rev_per_recharge`, `sms_rev_per_recharge`, `monetary_polarity = total_arpu^1.5/(X10+0.1)`, `log1p_arpu`, `log1p_X9`, `log1p_X8`, `share_rev_data`, `share_rev_voice`, `share_rev_sms`, `hhi_spend_concentration = share_data^2 + share_voice^2 + share_sms^2` | Pelanggan ber-tiket besar & jarang beli pulsa cocok dengan denominasi ATM/m-banking; `hhi_spend_concentration` membedakan pengguna fokus data vs campuran. |
| **F3 (Unit Economics & Behavior)** | `avg_call_duration`, `rev_per_call_min`, `rev_per_call_freq`, `rev_per_mb`, `mb_per_recharge`, `arpu_per_call_minute`, `arpu_per_region`, `recharge_per_region`, `offnet_call_mins = X1*(1-X5)`, `offnet_sms_rev = X6*(1-X7)`, `workhour_call_mins = X1*X4`, `workhour_voice_rev = X2*X4`, `cross_operator_rev` | Memisahkan segmen pekerja kantoran (jam kerja tinggi, lintas operator) yang memiliki rekening bank aktif. |
| **F4 (Zero-Inflation & False-Zero Flags + Cat Combos)** | `is_zero_data (X8==0)`, `is_zero_data_rev (X9==0)`, `flag_free_data (X8>0 & X9==0)`, `flag_false_zero_call_freq (X3==0 & X2>0)`, `flag_false_zero_call_dur (X1==0 & X3>0)`, `flag_zero_recharge (X10==0)`, `flag_vip_banking`, `seg_atm_profile`, `seg_kiosk_profile`, **`cat_X9_q10`**, **`cat_ticket_q10`**, **`cat_segment_combo`** *(untuk CatBoost CTR!)* | Mengisolasi 32,6% segmen nol-data dan artefak pembulatan integer pada data latih/uji. |
| **F5 (Key Non-Linear Interactions)** | `X9_x_invX10`, `X2_x_X9_log`, `X9_x_X11`, `ticket_x_workhour`, `data_share_x_ticket`, `offnet_ratio_diff = X5 - X7`, `voice_to_data_rev_ratio = (X2+1)/(X9+1)` | Interaksi dua arah terkuat yang diidentifikasi pada `EXP_015`–`EXP_016`. |
| **F6 (Nested In-Fold OOF Target & Frequency Encoding)** | Empirical Bayes Smoothed OOF Target Encoding ($\hat{\mu}_b = \frac{n_b\bar{y}_b + m\pi}{n_b+m}, m=50$) pada `cat_rec_3m`, `cat_reg_3m`, `cat_X9_q10`, `cat_ticket_q10`, dan 2D grid `(cat_X9_q10 × cat_rec_3m)` + Frequency Encoding | Dihitung **nested inner-fold** di dalam `tr_mask` (zero target leakage!). Sangat membantu GBDT, Linear, SVM, dan MLP menangkap non-linearitas kategori. |
| **F7 (In-Fold Manifold & Prototype Density)** | Dalam ruang RankGauss in-fold: jarak Euclidean & Cosine ke sentroid `Y=1` dan `Y=0`, rasio jarak `d_pos/(d_neg+1e-6)`, serta **Inner-OOF Multi-Scale KNN Target Density** ($k \in \{30, 100\}$, distance-weighted) | Menangkap struktur topologi lokal pelanggan tanpa membuat model utama overfit memorisasi 1-NN. |

**Dual-Geometry Preprocessing:**
- **CatBoost:** Fitur numerik asli + kolom `cat_*` sebagai native `cat_features`!
- **XGBoost / LightGBM / HistGB / RF / ET:** Fitur numerik utuh tanpa distorsi *scaling*.
- **SVM / SVR / KNN / Spline GAM / Kernel Ridge / Neural / Parametrik:** Wajib **In-Fold `QuantileTransformer(output_distribution='normal')` (RankGauss) + `StandardScaler` + `clip(-5, 5)`**.

---

## 5. Pilar *Feature Selection* Multi-Tahap Bebas-Leakage (*4-Gate Nested Selection*)

Untuk memperbaiki kelemahan seleksi fitur global pada `05_advanced_variable_selection.R` (yang dihitung pada semua 45.000 baris sekaligus), PRD v5.0 mewajibkan **4-Gate Nested Feature Selection** yang dievaluasi melalui 5-fold CV identik:

```mermaid
flowchart LR
    Pool["60+ Kandidat Fitur FE v6"] --> G1["Gate FS-1: Variance & Collinearity<br/>Drop Var < 1e-6 & Redundan |rho| > 0.92<br/>(Khusus Kernel/Param: |rho| > 0.85)"]
    G1 --> G2["Gate FS-2: OOF Permutation Importance<br/>Drop AUC > 0 konsisten di >= 4/5 fold<br/>(Bebas bias Gain fitur kontinu!)"]
    G2 --> G3["Gate FS-3: Null-Importance / Boruta<br/>50x Permuted Y Shadow Threshold<br/>(Wajib > Persentil ke-95 Null)"]
    G3 --> G4["Gate FS-4: Stability & Group Ablation<br/>Hanya pertahankan kelompok Fk jika<br/>Delta CV AUC > 1-2 SE (Paired Bootstrap)"]
    G4 --> V1["View 1: FS_CatBoost<br/>(Num + Native Cat)"]
    G4 --> V2["View 2: FS_GBDT_Trees<br/>(Optimal Tree Subset)"]
    G4 --> V3["View 3: FS_Kernel_Param<br/>(Low-VIF RankGauss Subset)"]
```

- **Aturan Pembuangan Ketat:** Sebuah fitur hanya dibuang bila gagal di **$\ge 2$ dari 3 gerbang (`FS-2`, `FS-3`, `FS-4`)** DAN penghapusannya tidak menurunkan OOF ROC-AUC melebihi $1 \times \text{SE}_{\text{boot}}$.
- **Manfaat *Family-Specific Feature Views*:** Pohon/CatBoost tetap menikmati interaksi diskrit & native `cat_features`, sementara **SVM, SVR, QDA, LDA, dan ElasticNet** mendapat matriks rendah kolinearitas ($|\rho| < 0.85$) sehingga margin hyperplane & inversi matriks kovarians jauh lebih stabil!

---

## 6. Kebijakan Mutlak: ZERO ONE-SHOT MODELS (*Mandatory Hyperparameter Tuning Matrix*)

> [!IMPORTANT]
> **ATURAN KERAS PRD v5.0 (`NO-ONE-SHOT POLICY`):**  
> **DILARANG KERAS** menjalankan atau memasukkan model *one-shot* (hyperparameter default / tebakan tangan tunggal) ke dalam evaluasi maupun meta-ensemble!  
> **SETIAP base learner** dari seluruh 5 makro-famili **WAJIB** menjalani **Nested Inner-CV Hyperparameter Tuning** (Optuna TPE / Structured Grid Search **eksklusif pada inner split di dalam `tr_mask`**, sama sekali tidak menyentuh outer `va_mask`!).

### Tabel Ruang Pencarian Tuning Wajib untuk Seluruh Model (24 Model — 100% Tuned!)

| Makro-Famili | ID Model | Metode Tuning & Budget | Ruang Pencarian Hyperparameter Eksak (In-Fold) |
| :--- | :--- | :--- | :--- |
| **A1. CatBoost Suite (6 Variasi)** | `CB1_NativeCat_Ordered` | Optuna TPE (40 trials) | `depth` `[4..8]`, `l2_leaf_reg` `[1..30]`, `random_strength` `[0.2..5]`, `border_count` `{64,128,254}`, `max_ctr_complexity` `{2,3}`, `scale_pos_weight` `{1.0, 2.09, 4.356}` |
| | `CB2_Symmetric_Optuna` | Optuna TPE (60 trials) | `depth` `[4..8]`, `l2_leaf_reg` `[1..30]`, `random_strength` `[0.2..5]`, `bootstrap_type` `{Bayesian, Bernoulli, MVS}`, `bagging_temperature`/`subsample`, `rsm` `[0.45..0.95]`, `border_count` `{64,128,254,512}`, `feature_border_type`, `scale_pos_weight` `[1.0..4.5]` |
| | `CB3_Lossguide_MVS` | Optuna TPE (35 trials) | `grow_policy='Lossguide'`, `max_leaves` `[16..64]`, `min_data_in_leaf` `[15..120]`, `l2_leaf_reg` `[1..25]`, `bootstrap_type='MVS'`, `subsample` `[0.55..0.90]`, `scale_pos_weight` `{1.0, 2.09, 4.356}` |
| | `CB4_Depthwise_Tuned` | Optuna TPE (30 trials) | `grow_policy='Depthwise'`, `depth` `[4..8]`, `min_data_in_leaf` `[15..100]`, `l2_leaf_reg` `[1..25]`, `rsm` `[0.5..0.95]` |
| | `CB5_FocalLoss_Tuned` | Optuna TPE (30 trials) | `loss_function='Focal'`, `focal_alpha` `[0.55..0.85]`, `focal_gamma` `[0.5..2.5]`, `depth` `[4..7]`, `l2_leaf_reg` `[1..25]` + In-Fold Platt Cal |
| | `CB6_EasyEnsemble_Tuned` | Optuna TPE (25 trials) | `depth` `[4..7]`, `l2_leaf_reg` `[2..25]`, `random_strength` `[0.5..4]`, `bag_ratio` `{1.0, 1.5}`, `n_bags=10` + Bayes Prior-Shift Cal |
| **A2. GBDT & Bagging Imbalanced** | `XGB_CostSens_Tuned` | Optuna TPE (40 trials) | `scale_pos_weight` `[1.0..5.5]`, **`max_delta_step` `{0,1,3,5}`**, `max_depth` `[3..7]`, `min_child_weight` `[3..30]`, `subsample` `[0.6..0.9]`, `colsample_bytree` `[0.45..0.9]`, `reg_alpha`, `reg_lambda`, `gamma` |
| | `XGB_EasyEns_Tuned` & `XGB_BalanceCascade_Tuned` | Optuna TPE (35 + 25 trials) | `max_depth` `[3..7]`, `min_child_weight` `[3..30]`, `reg_lambda` `[0.5..25]`, `bag_ratio` `{1.0, 1.5}`, `n_stages` `{4,5,6}`, `keep_frac` `[0.5..0.8]` |
| | `XGB_DataLevel_Suite` (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `SMOTE-ENN`) | Optuna TPE (30 trials / metode) | `resampler` `{ROS, RUS, SMOTE, SMOTE-NC, SMOTE-Tomek, SMOTE-NC+ENN}`, `sampling_ratio` `{0.35, 0.50, 0.75, 1.00}`, `k_neighbors` `{3,5,7}`, `max_depth` `[3..7]`, `min_child_weight` `[5..35]`, `reg_lambda` `[1..25]` + `max_delta_step` `{0,1,3}` |
| | `LGB_EasyEns_Tuned` & `LGB_DataLevel_Suite` (`ROS`, `RUS`, `SMOTE-NC`, `ADASYN`, `SMOTE-ENN`) | Optuna TPE (40 + 35 trials) | `resampler` `{ROS, RUS, SMOTE, SMOTE-NC, ADASYN, SMOTE-Tomek, SMOTE-NC+ENN}`, `sampling_ratio` `{0.35, 0.50, 0.75, 1.00}`, `num_leaves` `[15..63]`, `max_depth` `[4..9]`, `min_child_samples` `[15..100]`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda` |
| | `HistGB_Tuned` | Optuna TPE (25 trials) | `max_leaf_nodes` `[15..63]`, `min_samples_leaf` `[15..80]`, `l2_regularization` `[0.1..20]`, `max_bins` `{128, 255}`, `class_weight` `{None, balanced}` |
| | `BalancedRF_Tuned` & `BalancedET_Tuned` | Optuna TPE (20 trials each) | `max_depth` `[10..22]`, `min_samples_leaf` `[3..25]`, `max_features` `[0.30..0.75]`, `class_weight` `{balanced, balanced_subsample, {0:1,1:2.09}}` |
| **B. Tuned SVM & SVR (Upgraded)** | `LinearSVM_Tuned` | Grid Search (24 combos) | `C` `{0.001, 0.005, 0.02, 0.1, 0.5, 2.0}`, `pos_weight` `{1.0, 2.09, 3.2, 4.356}` + Platt Cal |
| | `Nystroem_MultiGamma_SVM` | Optuna TPE (30 trials) | Multi-$\gamma$ concatenation ($\gamma_1 \in [0.003, 0.012], \gamma_2 \in [0.015, 0.050]$), `n_components` `{1000, 1800}`, `C` `[0.01..5.0]`, `pos_weight` `[1.5..4.5]` + Platt Cal |
| | `Nystroem_MultiGamma_SVR` | Optuna TPE (35 trials) | Multi-$\gamma$ concatenation, `n_components` `{1000, 1800}`, `C` `[0.02..5.0]`, `epsilon` `[0.01..0.25]`, `pos_weight` `[1.5..4.5]` + Platt Cal |
| | `Bagged_Exact_RBF_SVC` & `SVR` | Parallel Grid (16 combos each) | `C` `{0.3, 1.0, 3.0, 8.0}`, `gamma` `{0.008, 0.018, 0.035, 0.06}`, `epsilon` `{0.05, 0.12}` (SVR), `bag_ratio` `{1.0, 1.5}` + Platt Cal |
| **C. Tuned Non-Parametric** | `Spline_GAM_Tuned` | Optuna TPE (30 trials) | `n_knots` `{4, 6, 8, 10}`, `degree` `{2, 3}`, `knots` `{uniform, quantile}`, `C` `[0.01..5.0]`, `pos_weight` `{1.0, 2.09, 4.356}` + Bayes Shift |
| | `KernelRidge_RBF_Tuned` | Grid Search (20 combos) | `gamma` `{0.006, 0.012, 0.025, 0.05}`, `alpha` `{0.5, 2.0, 8.0, 25.0, 80.0}` + Platt Cal |
| | `KNN_MultiScale_Tuned` | Grid Search (18 combos) | `k` `{30, 60, 100, 160}`, `metric` `{euclidean, cosine, manhattan}`, `weights` `{uniform, distance}` |
| **D. Tuned Parametric** | `ElasticNet_Inter_Tuned` | Optuna TPE (25 trials) | `C` `[0.005..5.0]`, `l1_ratio` `[0.0..1.0]`, `pos_weight` `{1.0, 2.09, 4.356}` + Bayes Shift |
| | `Shrinkage_LDA_Tuned` | Grid Search (12 combos) | `shrinkage` `{auto, 0.01, 0.05, 0.15, 0.35, 0.60}`, priors `{empirical, balanced}` + Platt Cal |
| | `Reg_QDA_Tuned` & `GNB_Tuned` | Grid Search (15 combos) | `reg_param` `[0.02..0.90]` (QDA), `var_smoothing` `[1e-9..1e-1]` (GNB) + **Wajib In-Fold Platt Calibration** (memperbaiki Brier `0.17–0.23` dari `EXP_017`!) |
| **E. Tuned Deep Neural** | `TabMLP_ResFocal_Tuned` | Optuna TPE (25 trials, GPU) | `d_hid` `{64, 128, 256}`, `n_blocks` `{1, 2, 3}`, `dropout` `[0.10..0.40]`, `lr` `[3e-4..3e-3]`, `weight_decay` `[1e-4..1e-2]`, `focal_alpha` `[0.60..0.85]`, `focal_gamma` `[0.5..2.5]` + Platt Cal |
| **Meta-Stacker (Nested!)** | `ENS_1_Logit`, `ENS_2_Simplex`, `ENS_3_Rank` | Nested Inner-CV Tuning | Tuning penalti L2 $\lambda \in [10^{-4}, 10^1]$, temperatur kalibrasi $T$, serta jumlah iterasi Caruana Hill-Climbing **murni pada `tr_mask`**! |

---

## 7. Pilar Cross-Validation & Disiplin Metrik 2-Lapis (Anti-Leakage & Anti-Overfitting)

### 7.1 Arsitektur Nested Cross-Validation (Outer 5-Fold Bit-Exact + Inner 3-Fold Tuning)
```mermaid
flowchart TD
    Data["45.000 Data Latih (ID Dibuang)"] --> Outer["Outer 5-Fold Stratified CV Bit-Exact<br/>data/cv_folds.parquet (Seed 1581 | SHA256 feb32c5146ef34de)"]
    Outer --> FoldK["Outer Fold k (tr_mask = 36.000 | va_mask = 9.000)"]
    FoldK --> Inner["Inner 3-Fold Stratified CV (HANYA di dalam tr_mask!)"]
    Inner --> StepA["1. Fit FE F6/F7, RankGauss, Feature Selection & Imbalanced Resampling<br/>2. Optuna / Grid Tuning memaksimalkan J_opt = AUC + 0.15*PR_AUC - 0.25*Brier<br/>3. Fit Platt / Segmented Calibration & Threshold t*_k untuk Balanced Accuracy"]
    StepA --> Refit["Refit Model Terbaik pada tr_mask (36.000) dengan Multi-Seed Averaging (3-5 seeds)"]
    Refit --> Eval["Evaluasi Jujur 100% Out-Of-Fold pada va_mask (9.000)"]
    Eval --> Agg["Agregasi 45.000 OOF -> Nested Meta-Stacker -> Paired Bootstrap (500x) vs Baseline"]
```

### 7.2 Pemilihan Metrik yang Tepat (Mengapa Tidak Boleh Tuning Langsung pada BA 0.50?)
1. **Lapis 1 — Metrik Tuning & Seleksi Model (Halus, *Threshold-Free*, & *Calibration-Aware*):**
   - **Primary Metric:** **OOF ROC-AUC** (mengukur kualitas pemeringkatan global yang secara langsung menentukan batas atas maksimum Balanced Accuracy di semua threshold).
   - **Imbalanced Precision Metric:** **OOF PR-AUC (Average Precision)** (sangat sensitif pada kelas minoritas 18,67% dibanding ROC-AUC saat false positives membludak).
   - **Calibration Metric:** **Brier Score** & **Expected Calibration Error (ECE)** (menjamin probabilitas pasca-resampling jujur untuk penggabungan meta-stacking & Bayes thresholding).
   - **Composite Objective Optuna:**
     $$J_{\text{opt}} = \text{ROC-AUC} + 0.15 \cdot \text{PR-AUC} - 0.25 \cdot \text{Brier}$$
2. **Lapis 2 — Metrik Keputusan Kompetisi & Generalisasi Private 70%:**
   - **Metrik Utama:** **Strictly Nested-CV Balanced Accuracy ($\text{BA}_{\text{nested}}$)** — threshold $t^*_k$ dioptimalkan hanya pada `tr_mask`, diuji pada `va_mask`.
   - **Audit 5 Rezim Threshold:** Laporkan serentak BA pada (a) $t^*_{\text{nested}}$ global, (b) $t^*_{\text{seg}}$ terpisah (`X8==0` vs `X8>0`), (c) Prior $\pi = 18.67\%$, (d) Vertex $13.34\%$, dan (e) Valley $12.86\%$.
   - **Gerbang Signifikansi Statistik (Aturan `PRD_v2` FR-1.4):** Perubahan arsitektur/fitur/resampling **HANYA diterima** jika peningkatan OOF AUC atau Nested BA memenuhi **$\Delta\text{CV} > 2 \times \text{SE}_{\text{bootstrap}}$** (500 paired bootstrap resamples), dengan **Fold SD rendah** ($\text{SD}_{\text{fold}} < 0.005$) dan **OOF-vs-Test KS-Statistic $< 0.03$**.

---

## 8. Roadmap Eksekusi 4 Fase & Tata Kelola Risiko (25–28 Nov 2026)

| Fase | Target & Mode | Kuota Submit | Kriteria Lanjut (Go/No-Go Gate) |
| :---: | :--- | :---: | :--- |
| **Fase 1** | **Audit Diagnostik Kunci & Rezim Threshold** (cek Discussion + opsional 2 uji: `EXP_017 ENS_1 @ 37.5%` vs `@ 13.34%`) | `0–2` *(wajib izin eksplisit Anda)* | Teridentifikasi pasti apakah jalur kompetisi **Jalur A (Bayes-Opt `~37%`)** atau **Jalur B (Teacher-Mimicking / Khusus)**. |
| **Fase 2** | **`EXP_018` di Kaggle Cloud (NON-SUBMISSION):** FE v6 + 4-Gate Nested Feature Selection + 4-Tier Imbalanced Ablation + **6 Variasi CatBoost Tuned (Optuna)** | **`0`** | Minimal 1 variasi CatBoost Tuned / FE v6 / Tier-2–3 Imbalanced melampaui `A10_CatBoost_Natural` (`0.77588`) atau menaikkan Nested BA $> 2\,\text{SE}$. |
| **Fase 3** | **`EXP_019` Grand Fusion di Kaggle Cloud (NON-SUBMISSION):** Penyatuan seluruh model ter-tuning (`EXP_018` CatBoost Suite + `EXP_017` Upgraded Multi-Gamma SVR/SVM + Spline GAM + Residual TabMLP + EasyEns/BalanceCascade) + Nested Stacker + Segmented Calibration + 5-Seed Averaging | **`0`** | OOF AUC bebas-leakage **$> 0.7785$**, Nested BA **$\ge 0.712+$**, Brier **$< 0.1265$**, Worst-Case Teacher-Sim BA **$\ge 0.90$**, 0 CSV. |
| **Fase 4** | **Seleksi Manual 2 Final Submissions + Deliverable Akademis `STA1581`:** Kunci **Slot #1 (Attack / High-Upside sesuai Jalur Fase 1)** & **Slot #2 (Private 70% Minimax Hedge / Fold SD Terendah)**, lalu kompilasi RMarkdown `.html` & Presentasi `.pdf` (20 menit) | `2–4` *(wajib izin eksplisit Anda)* | 2 Final dipilih manual sebelum 28 Nov 23:59 WIB; HTML & PDF terverifikasi lengkap. |

---

## 9. Kepatuhan & Batasan Non-Negotiable

1. **100% Apache Parquet-Only (Zero CSV):** Seluruh tabel, OOF, test probabilities, log Optuna, dan ledger wajib `.parquet`.
2. **Orkestrasi R & Kaggle Private Kernel:** Seluruh pipeline diorkestrasi via skrip R (`modeling_script/`), berjalan pada Kaggle Private Kernel dengan verifikasi hash fold `feb32c5146ef34de`.
3. **Zero One-Shot Models & Zero Second-Order Leakage:** Tidak ada model untuned dan tidak ada distillation/stacking memakai OOF global.
4. **Zero Autonomous Submission:** Agen AI dilarang mengeksekusi submission ke Kaggle tanpa persetujuan eksplisit tertulis pengguna.
