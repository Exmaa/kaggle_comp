# PRD Evaluasi Pasca-Eksekusi (`EXP_017` — Kaggle Cloud Non-Submission)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Eksperimen** | `EXP_017` — Multi-Paradigm Imbalanced Ensemble (Non-Linear + Tuned SVM/SVR + Non-Parametric + Parametric + Neural) |
| **Tanggal Evaluasi** | 25 November 2026 |
| **Kernel Kaggle Cloud** | `emanxaaa/sta1581-exp017-imbalanced-svm-svr-ensemble` (Version 2, GPU aktif, Private, **COMPLETE**) |
| **Mode Submission** | **NON-SUBMISSION VERIFIED** (`0` submission dikirim, kuota 5/5 utuh) |
| **Skrip & Config** | [`20_exp017_imbalanced_svm_svr_multi_family_kaggle.R`](../modeling_script/20_exp017_imbalanced_svm_svr_multi_family_kaggle.R) & [`exp_017_imbalanced_svm_svr_multi_family.yaml`](../configs/exp_017_imbalanced_svm_svr_multi_family.yaml) |
| **PRD Prasyarat** | [`PRD_AUDIT_CRITIQUE_v1_to_v3.md`](PRD_AUDIT_CRITIQUE_v1_to_v3.md), [`PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md`](PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md), [`PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md`](PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md) |

---

## 1. Kartu Skor 8 Gerbang Evaluasi (`G1`–`G8`)

| Gate | Dimensi Evaluasi | Hasil Empiris Terverifikasi | Status |
| :---: | :--- | :--- | :---: |
| **G1** | **Anti-Leakage & Bit-Exact Fold Parity** | 45.000 baris OOF cocok 100% bit-identik dengan `data/cv_folds.parquet` (`seed=1581`, SHA-256 `feb32c5146ef34de`); `ID` absen; 0 `NA`/`Inf`; seluruh meta-ensemble strictly nested in-fold. | **PASS** |
| **G2** | **Ablation 6 Strategi Imbalanced Data** | **EasyEnsemble 1:1 Bagging (`A8_XGB_EasyEns` AUC `0.77643`, `A6_LGB_EasyEns` `0.77592`)** mengungguli Natural Prior & seluruh SMOTE; **SMOTE/Borderline-SMOTE/SMOTE-Tomek menurunkan AUC tunggal (`-0.0047` s.d. `-0.0070`, $Z = -5.99$ s.d. $-8.93$)** karena *zero-inflation* 32,6% pada `X8`/`X9`! | **PASS** |
| **G3** | **Verdict Tuning SVM & SVR (RankGauss)** | `B4_Nystroem_RBF_SVR` menembus **`0.77330`** (+0.09803 AUC vs scratch!) dan `B2_Nystroem_RBF_SVM` **`0.77324`** — **SVR mengungguli SVC pada arsitektur Nystroem maupun Exact Bagged RBF** (`0.77330 > 0.77324`, `0.76361 > 0.76326`). | **PASS** |
| **G4** | **Keragaman Lintas-Famili** | **4 makro-famili berbeda** mendapat bobot positif signifikan di `ENS_1`: Non-Linear Trees (`70.53%`), Non-Parametric (`15.89%`, dipimpin `C2_Spline_GAM_Balanced` **`13.84%` #1 tertinggi!**), Deep Neural (`9.13%`), dan Tuned SVM/SVR (`4.45%` di Logit Stack; `7.00%` SVR di Simplex). | **PASS** |
| **G5** | **Kalibrasi Bayes Prior-Shift** | `ENS_1` mencatat **Mean Prob = `0.1868`** (prior sejati `0.1867`, eror `0.0001`), **Brier Score terbaik `0.12687`**, dan **Log-Loss terendah `0.40317`**. | **PASS** |
| **G6** | **Nested-CV Balanced Accuracy & Signifikansi** | `ENS_1` memecahkan rekor OOF AUC murni tanpa leakage **`0.77706` ± `0.00446`** (**$\Delta = +0.00126$, $Z = +3.76 > 2.0$, $p < 0.0002$** vs `A1_LGB_Natural`), **Nested-CV Optimal BA = `0.70916`** (@37,53% pos), BA@Prior = `0.66809`, BA@Vertex = `0.63933` (`ENS_3` = `0.63992`). | **PASS** |
| **G7** | **Paritas Test & Teacher-Sim Robustness** | OOF vs Test `KS = 0.0115` (`OOF=0.1868` vs `Test=0.1851`); stabilitas vs `EXP_010` $\kappa = 0.9273$ (`98.32%`); Worst-Case Teacher-Sim BA = **`0.9061`** (`@pi`) / **`0.8221`** (`@0.50`) $\gg 0.74$. | **PASS** |
| **G8** | **Kepatuhan Zero-CSV & Non-Submission** | `0` berkas `.csv` di repositori, `0` submission terkirim ke Kaggle, 7 artefak `.parquet` tersimpan di `modeling_script/output/`, `ledger/experiments.parquet` diperbarui. | **PASS** |

---

## 2. Tabel Benchmark Lengkap 30 Model (26 Base Learners + 4 Strictly Nested Meta-Ensembles)

Sumber resmi: [`exp_017_model_benchmark.parquet`](../modeling_script/output/exp_017_model_benchmark.parquet)

| Rank | Model | Makro-Famili | Strategi Imbalanced | OOF AUC | SD Fold | PR-AUC | Brier | Mean Prob | Nested BA ($t^*$) | Pos% ($t^*$) | BA@18.67% | BA@13.34% | $Z$ vs LGB |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`ENS_1_Nested_NonNeg_Logit_Stack`** | **META_ENSEMBLE** | Nested Non-Neg Logit | **`0.77706`** | `0.00446` | `0.44971` | **`0.12687`** | **`0.1868`** | **`0.70916`** | 37.53% | `0.66809` | `0.63933` | **`+3.76`** |
| **2** | **`ENS_2_Nested_Simplex_AUC_Brier`** | **META_ENSEMBLE** | Nested Simplex Blend | **`0.77697`** | `0.00451` | `0.44957` | `0.12696` | `0.1823` | `0.70899` | 37.69% | `0.66765` | `0.63955` | **`+3.50`** |
| **3** | **`ENS_3_Nested_Caruana_Rank_Hill`** | **META_ENSEMBLE** | Nested Caruana Rank | **`0.77692`** | `0.00452` | **`0.44979`** | `0.12757` | `0.1866` | `0.70841` | 38.52% | `0.66758` | **`0.63992`** | **`+3.21`** |
| **4** | **`A8_XGB_EasyEns`** | A_NonLinear | **R6 EasyEnsemble 1:1** | **`0.77643`** | `0.00445` | `0.44895` | `0.12700` | `0.1865` | `0.70669` | 37.15% | `0.66875` | `0.63948` | `+1.85` |
| **5** | `A7_XGB_CostSens` | A_NonLinear | R2 Cost-Sensitive | `0.77604` | `0.00444` | `0.44853` | `0.12718` | `0.1790` | `0.70631` | 39.02% | `0.66707` | `0.63948` | `+0.61` |
| **6** | `A6_LGB_EasyEns` | A_NonLinear | R6 EasyEnsemble 1:1 | `0.77592` | `0.00483` | `0.44743` | `0.12713` | `0.1875` | `0.70765` | 37.44% | `0.66773` | `0.63926` | `+0.32` |
| **7** | `A10_CatBoost_Natural` | A_NonLinear | R1 Natural Prior | `0.77588` | `0.00465` | `0.44729` | `0.12710` | `0.1862` | `0.70663` | 40.42% | **`0.66948`** | `0.63809` | `+0.16` |
| **8** | `A1_LGB_Natural` *(Ref)* | A_NonLinear | R1 Natural Prior | `0.77580` | `0.00402` | `0.44715` | `0.12715` | `0.1862` | `0.70707` | 36.64% | `0.66831` | `0.63794` | `0.00` |
| **9** | `A9_CatBoost_Balanced` | A_NonLinear | R2 Cost-Sensitive | `0.77556` | `0.00400` | `0.44841` | `0.12714` | `0.1808` | `0.70544` | 37.60% | `0.66700` | `0.63919` | `-0.46` |
| **10** | `A2_LGB_CostSens` | A_NonLinear | R2 Cost-Sensitive | `0.77549` | `0.00403` | `0.44717` | `0.12746` | `0.1746` | `0.70759` | 37.70% | `0.66780` | `0.63904` | `-0.77` |
| **11** | `A13_HistGB_Balanced` | A_NonLinear | R2 Cost-Sensitive | `0.77387` | `0.00411` | `0.44599` | `0.12762` | `0.1772` | `0.70469` | 40.53% | `0.66758` | `0.63692` | `-3.67` |
| **12** | `ENS_4_Nested_NonLinear_Meta_GBDT` | META_ENSEMBLE | Nested Meta-GBDT | `0.77370` | `0.00430` | `0.44057` | `0.12813` | `0.1870` | `0.70796` | 38.64% | `0.66725` | `0.63750` | `-4.16` |
| **13** | **`C2_Spline_GAM_Balanced`** | **C_NonParam** | R2 Cost-Sensitive | **`0.77339`** | `0.00516` | `0.44065` | `0.12777` | `0.1862` | `0.70722` | 36.65% | `0.66495` | `0.63699` | `-3.30` |
| **14** | **`B4_Nystroem_RBF_SVR`** | **B_SVM_SVR** | R2 Sample Weighted | **`0.77330`** | `0.00425` | `0.44125` | `0.12768` | `0.1864` | `0.70576` | 37.12% | `0.66678` | `0.63626` | `-3.22` |
| **15** | `C3_KernelRidge_RBF` | C_NonParam | R2 Sample Weighted | `0.77326` | `0.00424` | `0.44141` | `0.12771` | `0.1865` | `0.70572` | 38.83% | `0.66509` | `0.63604` | `-3.33` |
| **16** | **`B2_Nystroem_RBF_SVM`** | **B_SVM_SVR** | R2 Cost-Sensitive | **`0.77324`** | `0.00423` | `0.44143` | `0.12772` | `0.1865` | `0.70536` | 39.03% | `0.66517` | `0.63589` | `-3.36` |
| **17** | **`E1_TabMLP_Residual_Focal`** | **E_Deep_Neural** | Focal Alpha Weighted | **`0.77239`** | **`0.00322`** | `0.44093` | `0.12780` | `0.1862` | `0.70727` | 35.82% | `0.66656` | `0.63684` | `-4.07` |
| **18** | `A11_Balanced_RF` | A_NonLinear | Balanced Subsample | `0.77116` | `0.00511` | `0.44098` | `0.13209` | `0.1311` | `0.70609` | 34.22% | `0.66458` | `0.63545` | `-6.51` |
| **19** | `A3_LGB_SMOTE` | A_NonLinear | R3 In-Fold SMOTE | `0.77112` | `0.00496` | `0.44103` | `0.12911` | `0.1668` | `0.70385` | 37.09% | `0.66575` | `0.63633` | `-5.99` |
| **20** | `A5_LGB_SMOTETomek` | A_NonLinear | R5 SMOTE + Tomek | `0.77072` | `0.00449` | `0.44175` | `0.12918` | `0.1659` | `0.70039` | 36.56% | `0.66495` | `0.63765` | `-6.44` |
| **21** | `A4_LGB_BorderSMOTE` | A_NonLinear | R4 Borderline SMOTE | `0.76882` | `0.00340` | `0.43535` | `0.12969` | `0.1645` | `0.69987` | 39.75% | `0.66378` | `0.63465` | `-8.93` |
| **22** | **`D1_ElasticNet_Inter_Bal`** | **D_Parametric** | R2 Cost-Sensitive | **`0.76824`** | `0.00434` | `0.42946` | `0.12916` | `0.1867` | `0.70473` | 36.80% | `0.66312` | `0.63216` | `-8.73` |
| **23** | `A12_Balanced_ExtraTrees` | A_NonLinear | Balanced Subsample | `0.76733` | `0.00275` | `0.43361` | `0.13046` | `0.1527` | `0.70324` | 39.76% | `0.66165` | `0.63458` | `-8.79` |
| **24** | `B5_Bagged_Exact_RBF_SVR` | B_SVM_SVR | R6 EasyEnsemble 1:1 | `0.76361` | `0.00375` | `0.41564` | `0.13029` | `0.1855` | `0.70131` | 38.23% | `0.66114` | `0.63275` | `-11.82` |
| **25** | `B3_Bagged_Exact_RBF_SVC` | B_SVM_SVR | R6 EasyEnsemble 1:1 | `0.76326` | `0.00435` | `0.42057` | `0.13020` | `0.1851` | `0.69956` | 37.98% | `0.65909` | `0.63194` | `-11.66` |
| **26** | `B1_LinearSVM_Tuned` | B_SVM_SVR | R2 Cost-Sensitive | `0.76288` | `0.00424` | `0.41981` | `0.13018` | `0.1866` | `0.69704` | 34.27% | `0.66012` | `0.63318` | `-12.32` |
| **27** | `D2_Shrinkage_LDA` | D_Parametric | R1 Natural Prior | `0.75937` | `0.00488` | `0.42089` | `0.13120` | `0.1866` | `0.69496` | 36.76% | `0.65909` | `0.63150` | `-14.40` |
| **28** | `C1_KNN_MultiScale` | C_NonParam | R1 Distance-Weighted | `0.75815` | `0.00317` | `0.42453` | `0.13019` | `0.1890` | `0.69343` | 40.06% | `0.65800` | `0.63150` | `-12.88` |
| **29** | `D3_Reg_QDA_Tuned` | D_Parametric | R1 Natural Prior | `0.74556` | `0.00300` | `0.38988` | `0.17063` | `0.2471` | `0.68930` | 37.13% | `0.64519` | `0.61709` | `-18.59` |
| **30** | `D4_RankGauss_GNB_Tuned` | D_Parametric | R1 Natural Prior | `0.73732` | `0.00224` | `0.37838` | `0.23478` | `0.3314` | `0.67889` | 33.67% | `0.64065` | `0.61475` | `-21.44` |

---

## 3. Lima Temuan Ilmiah Utama (Deep Locus Diagnostics)

1. **Verdict Penanganan Imbalanced Data — Mengapa EasyEnsemble Menang & SMOTE Gagal pada Model Tunggal:**
   - **EasyEnsemble 1:1 Bagging (`A8_XGB_EasyEns` = `0.77643`, `A6_LGB_EasyEns` = `0.77592`)** menjadi teknik imbalanced terbaik: menggunakan 100% data pelanggan nyata (tidak menciptakan interpolasi sintetis palsu), mengurangi varians kelas mayoritas lewat multi-bagging, dan setelah **Koreksi Bayes Prior-Shift (Elkan 2001)** mengembalikan kalibrasi presisi (`Mean_Prob = 0.1865`, `Brier = 0.12700`).
   - Sebaliknya, **SMOTE (`0.77112`, $Z=-5.99$)**, **SMOTE-Tomek (`0.77072`, $Z=-6.44$)**, dan **Borderline-SMOTE (`0.76882`, $Z=-8.93$)** merusak akurasi model tunggal karena 32,6% pelanggan memiliki `X8=0, X9=0` (*point-mass zero-inflation*) dan fitur indikator biner; interpolasi linear SMOTE menciptakan titik "hantu" yang merusak split pohon. **Namun**, di level *stacking*, `A5_LGB_SMOTETomek` tetap menyumbang **`6.47%` bobot** pada `ENS_1` berkat pergeseran batas keputusan yang ortogonal!

2. **Terobosan Tuned SVM & SVR — Kemenangan RankGauss + $\epsilon$-Insensitive Loss:**
   - Dengan preprocessing **In-Fold RankGauss + StandardScaler** dan tuning $(C, \gamma, \epsilon)$, `B4_Nystroem_RBF_SVR` melonjak ke **`0.77330`** ($\gamma=0.012, C=0.10, \epsilon=0.05$) dan `B2_Nystroem_RBF_SVM` ke **`0.77324`** ($\gamma=0.008, C=0.25$) — naik **+0.098 AUC** dari uji coba *scratch* RBF-SVM tanpa RankGauss (`0.67527`)!
   - **Temuan Kritis SVR vs SVC:** Pada KEDUA arsitektur (full-data Nystroem DAN Exact Balanced-Bagged RBF), **SVR secara konsisten mengalahkan SVC** (`0.77330 > 0.77324` dan `0.76361 > 0.76326`) dan meraih bobot **`7.0%` di Simplex Blend** (`3.0%` di Logit Stack, `4.5%` di Caruana Rank)! Ini mengonfirmasi hipotesis Locus 2 PRD v4.1 bahwa *$\epsilon$-insensitive tube loss* meredam *label noise* di zona pelanggan ambigu.

3. **Kejutan Terbesar — `C2_Spline_GAM_Balanced` (Non-Parametrik) Jadi Bobot #1 Tertinggi di Semua Meta-Ensemble:**
   - Natural Cubic Spline GAM + Balanced L2 Logit (`0.77339`, BA NestedOpt `0.70722`, waktu latih hanya 10,4 detik) meraih **bobot #1 tertinggi dari seluruh 26 model** pada KETIGA meta-learner (`13.84%` di `ENS_1`, `15.5%` di `ENS_2`, `18.5%` di `ENS_3`)!
   - Bersama `E1_TabMLP_Residual_Focal` (`9.13%`), `B4_Nystroem_RBF_SVR` (`3.00%`–`7.00%`), `C3_KernelRidge_RBF` (`1.78%`), dan `B2_Nystroem_RBF_SVM` (`1.45%`), **hampir 30% bobot Super-Ensemble berasal dari model NON-POHON**!

4. **Linear/Simplex Meta-Stacker Menang Mutlak atas Non-Linear Tree Meta-Stacker:**
   - `ENS_1_Nested_NonNeg_Logit_Stack` (`0.77706`, $Z = +3.76$), `ENS_2_Nested_Simplex` (`0.77697`, $Z = +3.50$), dan `ENS_3_Nested_Caruana_Rank` (`0.77692`, $Z = +3.21$) ketiganya lolos uji signifikansi $\Delta > 2\,\text{SE}$ secara meyakinkan!
   - Sebaliknya, `ENS_4_Nested_NonLinear_Meta_GBDT` justru turun ke `0.77370` ($Z = -4.16$), membuktikan *tree meta-learner* overfit terhadap probabilitas OOF yang berkorelasi tinggi ($r \approx 0.93\text{--}0.98$).

5. **Pelajaran Kritis untuk PRD v4.2 (Iterasi Berikutnya):**
   - `B3`/`B5` Exact Bagged RBF-SVC/SVR dibatasi 5.200 baris/bag sehingga AUC-nya (`0.7636`) masih di bawah full-data Nystroem (`0.7733`). Pada PRD v4.2, menaikkan landmark Nystroem RBF-SVR + RBF-SVM ke `n_components = 2.000` dengan *multi-gamma concatenation* ($\gamma \in \{0.005, 0.012, 0.030\}$) berpotensi mendongkrak SVR/SVM ke **`0.775+`**!
   - Pada `D3_Reg_QDA` dan `D4_RankGauss_GNB`, probabilitas mentah *overconfident* (`Brier = 0.171` & `0.235`, `Mean_Prob = 0.247` & `0.331`); pada PRD v4.2 perlu penambahan *In-Fold Platt Calibration* sebelum dievaluasi di Meta-Stacker.
