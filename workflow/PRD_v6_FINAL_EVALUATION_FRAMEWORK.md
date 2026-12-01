# PRD Evaluasi Final v6.0 (14-Gate SOTA Evaluation Protocol & Private 70% Decision Rubric)
## Validasi Ketat TabPFN v2, TabM, RealMLP, CatBoost Suite, Imbalanced Showdown, TabArena (`T` vs `T+E`) & CalArena

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **6.0 — Final Evaluation PRD (14 Automated Gates `E1`–`E14`)** |
| **Status** | **FINAL EVALUATION SPECIFICATION — BELUM DIEKSEKUSI** |
| **PRD Master** | [`PRD_v6_SOTA_LITERATURE_TABPFN_PYTHON_MASTER.md`](PRD_v6_SOTA_LITERATURE_TABPFN_PYTHON_MASTER.md) |
| **PRD Eksekusi** | [`PRD_v6_FINAL_EXECUTION_PYTHON_GPU_CPU.md`](PRD_v6_FINAL_EXECUTION_PYTHON_GPU_CPU.md) |
| **Tanggal** | 25 November 2026 |
| **Baseline Bebas-Leakage Resmi** | **`EXP_017 ENS_1_Nested_NonNeg_Logit_Stack`**: OOF AUC = **`0.77706`** ± `0.00446`, PR-AUC = **`0.44971`**, Brier = **`0.12687`**, LogLoss = **`0.40317`**, Nested BA = **`0.70916`** (@37,53% pos) |

---

## 1. Kartu Skor 14 Gerbang Evaluasi Otomatis (`E1`–`E14`)

Setiap eksperimen (`EXP_020A`, `EXP_020B`, `EXP_020C`) wajib lolos audit otomatis pada 14 gerbang berikut:

| Gate | Dimensi Evaluasi | Kriteria Kuantitatif **PASS** | Keputusan Jika **FAIL** |
| :---: | :--- | :--- | :--- |
| **E1** | **Anti-Leakage & Bit-Exact Fold Parity** | 45.000 baris OOF cocok 100% dengan `data/cv_folds.parquet` (`feb32c5146ef34de`); `ID` absen; 0 `NA`/`NaN`/`Inf`; 100% FE `F6`/`F7`, FS, resampling, RankGauss, tuning, kalibrasi, & meta-stacking strictly nested in-fold. | **HARD STOP.** Tolak artefak dan perbaiki sumber kebocoran. |
| **E2** | **Audit `ZERO ONE-SHOT` & Overfit Gap** | 100% model memiliki log tuning Optuna/Grid (`exp_020X_tuning_log.parquet`); `Inner_CV_AUC - Outer_OOF_AUC` $< \mathbf{0.012}$ di seluruh model. | Persempit ruang pencarian / naikkan regularisasi. |
| **E3** | **Verdict FE v6 & 4-Gate Nested FS** | Ablasi grup `F1`–`F7` tercatat; fitur label-based (`F6`, `F7`) wajib lolos $\Delta\text{AUC} > +2\,\text{SE}$; 4 *Family Views* (`FS_TabPFN`, `FS_CatBoost`, `FS_GBDT`, `FS_Kernel_DL_Param`) tervalidasi. | Rollback grup fitur yang tidak lolos ke set 30 FE terkurasi. |
| **E4** | **Showdown Imbalanced: Level Data vs Level Model** | Matriks lengkap membandingkan **Level Data** (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-NC+ENN`) vs **Level Model** (`scale_pos_weight`+`max_delta_step`, `Penalty Cost`, `SqrtBalanced`, `Focal`, `EffNum`, `EasyEnsemble`, `BalanceCascade`, `Hybrid`) — dan menguji **hipotesis literatur (*Elor 2022 / CLIMB 2024*)** pada data telko kita! | Hanya metode dengan $Z > 0$ individual ATAU bobot meta $\ge 2\%$ konsisten di $\ge 4/5$ fold yang masuk final ensemble. |
| **E5** | **Verdict **TabPFN v2** Tuning & Scaling** | Membandingkan 3 rezim TabPFN (`Stratified 10k Bagged` vs `Balanced 1:1 EasyEns` vs `Tuned Temp + balance_probabilities`), memastikan `OOF_AUC >= 0.7740` (target `>= 0.777+`), `Fold_SD < 0.005`, dan korelasi Spearman vs GBDT $< 0.96$ (diversitas foundation model!). | Jika TabPFN kalah atau *skipped-net*, evaluasi apakah bobot meta-nya positif; jika tidak, drop secara transparan. |
| **E6** | **Verdict Modern Tabular DL (**TabM** & **RealMLP**)** | Membandingkan **TabM** (*ICLR 2025*) dan **RealMLP** (*NeurIPS 2024*) terhadap baseline neural `EXP_017 E1_TabMLP_Focal` (`0.77239`); target minimal 1 model DL menembus **`OOF_AUC >= 0.7745`** & **`BA_NestedOpt >= 0.7080`**! | Pertahankan arsitektur DL terbaik (TabM / RealMLP / ResTabMLP) berdasarkan skor `J_opt`. |
| **E7** | **Verdict CatBoost 6-Variasi Deep Tuning** | Minimal 1 variasi CatBoost (`CB1_NativeCat_Ordered`, `CB2_Symmetric_Optuna`, `CB3_Lossguide_MVS`, `CB4_Depthwise`, `CB5_Focal`, `CB6_EasyEns`) mengalahkan `EXP_017 A10_CatBoost_Natural` (`0.77588`) dengan $\Delta > +1\,\text{SE}$ (target $\ge \mathbf{0.7775}$). | Seleksi hanya variasi yang menambah AUC atau diversitas residu ($r < 0.985$). |
| **E8** | **Verdict Tuned Multi-Gamma SVM/SVR, Non-Param & Param** | `MultiGamma_Nystroem_RBF_SVR` & `SVM` melampaui `EXP_017` (`0.77330` / `0.77324`, target $\ge \mathbf{0.7745}$); `Spline_GAM_Tuned` melampaui `0.77339`; `Platt_RegQDA` & `Platt_RankGauss_GNB` memperbaiki Brier Score dari `0.171`/`0.235` menjadi **`< 0.135`**! | Pertahankan konfigurasi terbaik per famili yang lolos kalibrasi. |
| **E9** | **Verdict TabArena `T` vs `T+E` Regime** | Pembuktian eksplisit: apakah **Post-Hoc Ensembling Top-K konfigurasi (`T+E`)** mengalahkan **Single-Best Tuned (`T`)** secara signifikan ($\Delta\text{AUC} > +1\,\text{SE}$ dan/atau Brier lebih rendah) pada minimal 3 famili model! | Jika `T+E` tidak mengalahkan `T` pada suatu famili, gunakan `T` untuk efisiensi. |
| **E10** | **Audit **CalArena** Multi-Calibrator & Segmented Parity** | Membandingkan 4 kalibrator secara strictly nested: (1) *Exact Bayes Prior-Shift*, (2) *Temperature Scaling*, (3) *Beta Calibration*, (4) *Segmented `X8==0` vs `X8>0`*. Syarat PASS: `Mean_Prob ∈ [0.181, 0.192]`, `Mean_Prob(X8==0) ≈ 0.11 ± 0.01`, `Mean_Prob(X8>0) ≈ 0.22 ± 0.01`, **`ECE (10-bin) < 0.010`**, dan **`Brier < 0.1265`**. | Pilih pemenang kalibrator dengan **OOF Brier & Log-Loss terendah** (per *CalArena 2025*, jangan paksa Isotonic jika merusak Brier!). |
| **E11** | **Uji Signifikansi Utama ($\Delta > 2\,\text{SE}$) & 6-Family Diversity** | 500× Paired Bootstrap: Super-Ensemble Final (`EXP_020C`) WAJIB mengalahkan **`EXP_017 ENS_1` (`0.77706`, BA `0.70916`)** dengan **$Z \ge +2.0$** (target **OOF AUC $\ge 0.7785\text{--}0.7810+$**, **Nested BA $\ge 0.7115\text{--}0.718+$**), serta minimal **4–5 dari 6 makro-famili** mendapat bobot positif (total non-pohon $\ge 25\%$ berkat TabPFN + TabM/RealMLP + Spline + SVR/SVM!). | Jika tidak mengalahkan `EXP_017 ENS_1` sebesar $> 2\,\text{SE}$, dokumentasikan batas plafon data secara jujur & gunakan model paling stabil. |
| **E12** | **Audit 5 Rezim Balanced Accuracy & Sensitivitas Threshold** | Pelaporan penuh (`BA`, `Recall`, `Specificity`, `Precision`, `F1`, `Pos%`) pada: (1) Global $t^*_{\text{nested}}$, (2) Segmented $(t^*_0, t^*_1)$, (3) Prior `18.67%`, (4) Vertex `13.34%`, (5) Valley `12.86%`; kurva sensitivitas $\pm 2\%$ pos-rate menunjukkan $\Delta\text{BA} < 0.004$. | Gunakan Global $t^*$ jika Segmented tidak naik $> 2\,\text{SE}$. |
| **E13** | **Simulasi 2.000× Private 70% Risk & Teacher-Sim Minimax** | • `Fold_AUC_SD < 0.0045` & `OOF-Test KS < 0.025` <br>• **2.000× Monte-Carlo 30%/70%:** `P(EXP_020 > EXP_017 di 70% Private) >= 0.75`, catat `VaR 5% Private BA` & *Expected Shake-Down* <br>• **16+ Teacher-Sim:** Worst-Case BA `@pi` $\ge \mathbf{0.910}$, `@0.50` $\ge \mathbf{0.825}$. | Naikkan bobot model ber-varians terendah (`TabPFN + CatBoost + TabM + Spline GAM`) untuk Slot Final #2. |
| **E14** | **Governance Zero-CSV, Non-Submission & `STA1581` R-Bridge** | `0` berkas `.csv` di repo; `0` submit otomatis; `ledger/experiments.parquet` terupdate; seluruh tabel `.parquet` berhasil dibaca skrip R untuk kompilasi `.Rmd -> .html` & Slide `.pdf`. | Bersihkan artefak ilegal sebelum pelaporan final. |

---

## 2. Matriks Uji Hipotesis Literatur vs Empiris (Nilai Tambah Akademis Tertinggi!)

PRD Evaluasi Final v6.0 secara khusus menguji **5 Hipotesis SOTA Literatur 2022–2026** secara langsung pada data nyata telekomunikasi IPB (`N = 45.000`), yang akan menjadi daya tarik utama presentasi 20 menit `STA1581`:

| No | Hipotesis Literatur SOTA | Referensi Utama | Cara Uji Empiris di `EXP_020` |
| :---: | :--- | :--- | :--- |
| **H1** | *Blind SMOTE/ROS/RUS* merusak kalibrasi & tidak menaikkan AUC pada GBDT kuat; *Cost-Sensitive / EasyEnsemble / Boundary Cleaning* menang. | Elor & Averbuch-Elor (2022); van den Goorbergh et al. (*JAMIA* 2022); CLIMB (2024) | Bandingkan `D1`–`D9` vs `M1`–`M8` pada backbone XGB/LGB identik (Gate `E4`). |
| **H2** | `SMOTE-NC` dengan *stratum-lock* (`X8==0` vs `X8>0`) memperbaiki degradasi `SMOTE` naif pada data campuran *zero-inflated*. | Chawla et al. (SMOTE-NC) + diagnosis `EXP_017` | Uji paired bootstrap `D4_SMOTE_NC_Strat` vs `D3_SMOTE_RG` ($Z$-score). |
| **H3** | **TabPFN v2** (*in-context foundation model*) + **TabM** (*ICLR 2025*) + **RealMLP** (*NeurIPS 2024*) menyamai/melampaui GBDT dan menambah diversitas ortogonal besar pada ensemble. | Hollmann et al. (*Nature* 2025); Gorishniy et al. (*ICLR* 2025); Holzmüller et al. (*NeurIPS* 2024) | Cek AUC individual, korelasi Spearman vs GBDT, & bobot Meta-Stacker (Gates `E5`, `E6`, `E11`). |
| **H4** | **Post-Hoc Ensembling Top-K Configs (`T+E`)** mengalahkan pemilihan 1 konfigurasi terbaik (`T`) secara konsisten. | TabArena (*NeurIPS* 2025) | Bandingkan `Model (T)` vs `Model (T+E)` per famili (Gate `E9`). |
| **H5** | *Exact Bayes Prior-Shift* & *Beta/Temperature Calibration* mengalahkan *unconstrained Isotonic* pada Brier & ECE setelah resampling. | Elkan (2001); CalArena (2025) | Bandingkan 4 kalibrator secara strictly nested pada OOF Brier, LogLoss & ECE (Gate `E10`). |

---

## 3. Rubrik Keputusan Final Portfolio 2 Submissions (Menuju 28 Nov 23:59 WIB)

Setelah seluruh 14 Gerbang (`E1`–`E14`) diverifikasi **PASS** (dan hasil Uji Diagnostik Fase 1 diketahui jika Anda menyetujuinya), pemilihan **2 Final Submissions Manual di Kaggle** mengikuti rubrik matematis berikut:

1. **Final Slot #1 — *Primary Attack (SOTA Peak Performance)*:**
   - **Model:** Pemenang Gate `E11` (`EXP_020C` 6-Family `T+E` Nested Super-Ensemble dengan TabPFN v2 + TabM + RealMLP + CatBoost 6-Variant + EasyEnsemble XGB/LGB + Multi-Gamma SVR/SVM + Spline GAM).
   - **Rezim Threshold:** Mengikuti bukti terkonfirmasi dari Fase 1 (Jalur A Bayes-Optimal `~37%` atau Jalur B Teacher-Matched).
2. **Final Slot #2 — *Private 70% Minimax Shield (Anti-Shake-Down Insurance)*:**
   - **Model:** Kandidat dengan **`VaR 5% Private BA` tertinggi**, **`Fold_AUC_SD` & `Brier` terendah**, dan **Worst-Case Teacher-Sim BA tertinggi (`>= 0.91`)** (umumnya kombinasi berbobot seimbang antara `TabPFN v2` + `CatBoost Symmetric/EasyEns` + `TabM` + `Spline GAM`).
   - **Rezim Threshold:** Rezim pelindung komplementer (misal: jika Slot #1 menggunakan `~37.5%`, Slot #2 menggunakan `Prior 18.67%` atau `Vertex 13.34%` — atau sebaliknya!), sehingga tim `pecutAI` terlindungi secara optimal pada 70% Private Test yang tidak terlihat!
