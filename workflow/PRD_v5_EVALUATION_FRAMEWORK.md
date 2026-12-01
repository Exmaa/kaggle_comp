# PRD Evaluasi v5.1 (Scientific Evaluation Framework, 12 Gates & Private 70% Selection Rubric)
## Standar Validasi, Uji Hipotesis Statistik, Audit Kalibrasi & Keputusan Final Portfolio (`EXP_018`–`EXP_019`)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **5.1 — Evaluation PRD & Go/No-Go Governance Framework** |
| **Status** | **DRAFT SIAP REVIEW — BELUM DIEKSEKUSI** |
| **PRD Induk** | [`PRD_v5_MASTER_STRATEGY_CATBOOST_IMBALANCED_TUNED_CV.md`](PRD_v5_MASTER_STRATEGY_CATBOOST_IMBALANCED_TUNED_CV.md) |
| **PRD Eksekusi** | [`PRD_v5_EXECUTION_RUNBOOK.md`](PRD_v5_EXECUTION_RUNBOOK.md) |
| **Tanggal** | 25 November 2026 |
| **Baseline Pembanding Resmi** | **`EXP_017 ENS_1_Nested_NonNeg_Logit_Stack`**: OOF AUC = **`0.77706`** ± `0.00446`, PR-AUC = **`0.44971`**, Brier = **`0.12687`**, Log-Loss = **`0.40317`**, Nested BA = **`0.70916`** |

---

## 1. Filosofi Evaluasi: Mengapa Evaluasi yang Salah Merusak 70% Private LB?

Pada kompetisi ini, **30% Public LB (~1.500 baris, ~280 positif)** memiliki galat baku $\text{SE}(\text{BA}_{\text{pub}}) \approx 0.013$, sedangkan **70% Private LB (~3.500 baris, ~650 positif)** memiliki $\text{SE}(\text{BA}_{\text{priv}}) \approx 0.006$. Kesalahan evaluasi paling mematikan adalah:
1. Menilai model hanya dari 1 angka BA pada threshold kaku (misal 0.50 atau 13.34%).
2. Menerima peningkatan kecil (`+0.0005` AUC) yang ternyata murni noise ($Z < 2.0$) atau berasal dari *2nd-order OOF leakage* (seperti kejadian `EXP_014` `0.78664`).
3. Mengabaikan distorsi probabilitas pasca-resampling (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `scale_pos_weight`, `Focal Loss`) saat melakukan meta-stacking.

Oleh karena itu, seluruh hasil `EXP_018` dan `EXP_019` WAJIB dinilai secara otomatis melalui **12 Gerbang Evaluasi (`E1`–`E12`)** di bawah ini.

---

## 2. Kartu Skor 12 Gerbang Evaluasi Otomatis (`E1`–`E12`)

| Gate | Nama Gerbang | Kriteria Kuantitatif **PASS** | Tindakan Jika **FAIL** |
| :---: | :--- | :--- | :--- |
| **E1** | **Anti-Leakage & Bit-Exact Fold Parity** | 45.000 fold OOF cocok 100% dengan `data/cv_folds.parquet` (`feb32c5146ef34de`); `ID` absen; 0 `NA`/`NaN`/`Inf`; 100% resampling, FE `F6`/`F7`, RankGauss, tuning, kalibrasi & meta-stacking dilakukan strictly in-fold. | **HARD STOP.** Tolak seluruh hasil; perbaiki kebocoran sebelum evaluasi lanjutan. |
| **E2** | **Audit `ZERO ONE-SHOT` & Anti-Overfit Tuning** | 100% model tercatat memiliki riwayat tuning ($\ge 12\text{--}60$ trials di `exp_01X_tuning_trials_log.parquet`); selisih skor `Inner_CV_AUC - Outer_OOF_AUC` $< \mathbf{0.012}$ (membuktikan tuning tidak overfit ke inner fold!). | Sederhanakan ruang pencarian / naikkan regularisasi (`l2_leaf_reg`, `min_child_weight`, `random_strength`). |
| **E3** | **Verdict FE v6 & 4-Gate Nested Feature Selection** | Setiap kelompok fitur (`F1`–`F7`) diuji via *group ablation*: dipertahankan HANYA jika $\Delta\text{OOF\_AUC} > +1\,\text{SE}$ (atau $> +2\,\text{SE}$ untuk `F6`/`F7` berbasis label); 3 *family views* (`FS_CatBoost`, `FS_GBDT`, `FS_Kernel_Param`) mengalahkan atau menyamai set penuh dengan dimensi lebih ringkas. | Buang kelompok fitur yang gagal; simpan bukti penolakan di `exp_01X_feature_selection_audit.parquet`. |
| **E4** | **Showdown Imbalanced: Level Data vs Level Model** | Matriks ablasi lengkap membandingkan **Level Data** (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-NC+ENN`) vs **Level Model** (`scale_pos_weight`+`max_delta_step`, `Penalty Cost`, `SqrtBalanced`, `Focal Loss`, `Effective Number`, `EasyEnsemble`, `BalanceCascade`, `Hybrid`) pada metrik `OOF_AUC`, `PR_AUC`, `Brier`, `ECE`, `Nested_BA`, dan `Z_Score`. | Hanya metode yang menang secara individual ($Z > 0$) ATAU menyumbang bobot positif konsisten ($\ge 2\%$ di $\ge 4/5$ fold) di Meta-Stacker yang masuk ke `EXP_019`! |
| **E5** | **Verdict 6 Variasi CatBoost Deep Tuning** | Minimal 1 variasi CatBoost (`CB1`–`CB6`) melampaui `EXP_017 A10_CatBoost_Natural` (`OOF_AUC = 0.77588`, `BA_NestedOpt = 0.70663`) dengan $\Delta > +1\,\text{SE}$ (target $\text{AUC} \ge \mathbf{0.7770}$), dan variasi *grow policy* (`Symmetric`, `Lossguide`, `Depthwise`, `NativeCat`, `EasyEns`) menunjukkan korelasi residu $< 0.985$. | Pertahankan hanya variasi CatBoost yang menang di CV atau menambah diversitas terukur. |
| **E6** | **Audit Keragaman Lintas 5 Makro-Famili** | Matriks korelasi Spearman OOF terhitung lengkap; minimal **4 dari 5 makro-famili** (Non-Linear Trees/CatBoost, Tuned Multi-Gamma SVM/SVR, Non-Parametric Splines/KernelRidge/KNN, Parametric Calibrated, Deep Neural TabMLP) memperoleh bobot positif di Nested Meta-Stacker dengan total bobot non-pohon $\ge 15\%$. | Jika suatu makro-famili mendapat bobot 0%, audit kalibrasi (Brier/ECE) sebelum membuangnya. |
| **E7** | **Audit Kalibrasi Global & Segmented (`X8==0` vs `X8>0`)** | Pasca Bayes Prior-Shift + Platt/Segmented Calibration: <br>• Global `Mean_Prob` $\in [0.181, 0.192]$ (prior $\pi = 0.1867$) <br>• Segmen `X8 == 0`: `Mean_Prob` $\approx 0.11 \pm 0.01$ <br>• Segmen `X8 > 0`: `Mean_Prob` $\approx 0.22 \pm 0.01$ <br>• `ECE (10-bin)` $< \mathbf{0.012}$ & `Brier Score` $< \mathbf{0.12687}$ (lebih baik dari `EXP_017`!). | Terapkan Isotonic/Platt terpisah per segmen in-fold sebelum thresholding. |
| **E8** | **Signifikansi Statistik Utama ($\Delta > 2\,\text{SE}$)** | Uji **500× Paired Bootstrap** pada 45.000 baris OOF terhadap 2 benchmark: <br>1. vs `A1_LGB_Natural` (`0.77580`): WAJIB $Z > +3.5$ <br>2. vs `EXP_017 ENS_1` (`0.77706`, BA `0.70916`): **Target Upgrade $Z \ge +2.0$** ($\text{OOF\_AUC} \ge \mathbf{0.7780+}$, $\text{BA}_{\text{nested}} \ge \mathbf{0.7115+}$). | Jika tidak melampaui `EXP_017 ENS_1` sebesar $> 2\,\text{SE}$, pertahankan kesederhanaan (jangan tambah kompleksitas sia-sia!). |
| **E9** | **Evaluasi Multi-Rezim Balanced Accuracy & Sensitivitas Threshold** | Laporkan lengkap (BA, Recall, Specificity, Precision, F1, Pos%) pada **5 rezim**: <br>1. Global Nested-Opt $t^*_{\text{nested}}$ <br>2. Segmented Nested-Opt $(t^*_0, t^*_1)$ <br>3. Prior Bayes `18.67%` <br>4. Kaggle Vertex `13.34%` <br>5. Density Valley `12.86%` <br>Plus kurva sensitivitas threshold $\pm 2\%$ pos-rate ($\Delta\text{BA} < 0.004$ agar stabil di Private!). | Jika Segmented $(t^*_0, t^*_1)$ tidak mengalahkan Global $t^*$ sebesar $> 2\,\text{SE}$, tetap gunakan Global $t^*$ (lebih tahan overfit!). |
| **E10** | **Simulasi Stabilitas Private 70% & Uji *Shake-Down*** | • `Fold_AUC_SD` $< \mathbf{0.0048}$ & `Seed_SD` $< \mathbf{0.0010}$ <br>• OOF vs Test `KS-Statistic` $< \mathbf{0.025}$ (bebas *distribution shift*) <br>• **2.000× Monte-Carlo Split 30%/70% pada OOF:** Hitung distribusi `BA_Private_70%` (mean, SD, persentil ke-5 terburuk) dan probabilitas mengalahkan `EXP_017 ENS_1` di 70% Private ($P(\text{Win}_{\text{priv}}) \ge 0.75$!). <br>• Cohen's Kappa ($\kappa$) terhadap `EXP_010` & `EXP_017` tercatat. | Tingkatkan *seed averaging* (5 $\to$ 10 seeds) atau naikkan bobot model ber-varians terendah (`CatBoost Symmetric` + `Spline GAM` + `TabMLP`). |
| **E11** | **Teacher-Simulation Minimax Robustness** | Uji terhadap **16+ model Guru sintetis** (XGB, LGB, CatBoost, RF, GLM, SVM, SVR, MLP pada `@pi` & `@0.50`): <br>• Worst-Case BA vs `@pi` teachers $\ge \mathbf{0.900}$ <br>• Worst-Case BA vs `@0.50` teachers $\ge \mathbf{0.820}$ *(jauh di atas ambang SOP `AGENT.md` $\ge 0.74$!)*. | Tambah porsi ensemble guru yang paling menyimpang ke dalam Meta-Stacker. |
| **E12** | **Kepatuhan Governance, Parquet-Only & Deliverable** | `0` berkas `.csv` di seluruh repo; `0` submission otomatis tanpa izin; seluruh 8 artefak `.parquet` tersimpan + tercatat ke `ledger/experiments.parquet`; angka & tabel siap ditarik langsung oleh RMarkdown `.Rmd -> .html` dan Slide `.pdf`. | Bersihkan artefak non-standar sebelum pelaporan final. |

---

## 3. Metode Statistik & Rumus Resmi Evaluasi

1. **Balanced Accuracy (Metrik Resmi Kaggle):**
   $$\text{BA} = \frac{1}{2}\left(\frac{\text{TP}}{\text{TP} + \text{FN}} + \frac{\text{TN}}{\text{TN} + \text{FP}}\right)$$
2. **Expected Calibration Error (`ECE`, 10 bin kuantil):**
   $$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N}\Big|\text{acc}(B_b) - \text{conf}(B_b)\Big|$$
3. **Paired Bootstrap Significance Test ($B = 500$ resample identik berpasangan):**
   $$\Delta_b = M(\mathbf{y}^{(b)}, \hat{\mathbf{p}}_{\text{baru}}^{(b)}) - M(\mathbf{y}^{(b)}, \hat{\mathbf{p}}_{\text{ref}}^{(b)}), \qquad Z = \frac{\Delta_{\text{full}}}{\text{SD}(\Delta_1, \dots, \Delta_B)}$$
   Kenaikan dinyatakan **signifikan secara statistik** jika $Z > +2.0$ ($p < 0.0455$ dua arah) dan **sangat signifikan** jika $Z > +3.0$ ($p < 0.0027$).
4. **Simulasi Risiko 30% Public vs 70% Private (Monte-Carlo 2.000×):**
   Mengambil acak 2.000 kali partisi 5.000 baris OOF menjadi `1.500 Public (30%)` dan `3.500 Private (70%)` guna menghitung:
   - Korelasi $\rho(\text{BA}_{\text{pub}}, \text{BA}_{\text{priv}})$
   - *Expected Shake-Up/Shake-Down* $\mathbb{E}[|\text{BA}_{\text{priv}} - \text{BA}_{\text{pub}}|]$
   - **Persentil ke-5 terburuk (`VaR 5%`) dari $\text{BA}_{\text{priv}}$** sebagai dasar pemilihan Slot Final #2 (*Minimax Shield*).

---

## 4. Rubrik Pemilihan Portofolio 2 Final Submissions (Fase 4 — Wajib Pilih Manual!)

Kaggle mengizinkan pemilihan **tepat 2 Final Submissions** secara manual sebelum **28 November 2026 pukul 23:59 WIB**. Kedua slot WAJIB mengikuti **Rubrik Keputusan Berbasis Bukti** berikut (bukan sekadar memilih 2 skor Public LB tertinggi!):

| Slot Final | Peran Strategis | Kriteria Pemilihan Objektif dari Gates `E1`–`E12` | Perlindungan Terhadap Risiko |
| :---: | :--- | :--- | :--- |
| **Final Slot #1** | **Primary Attack (*High-Upside*)** | Model dengan **OOF AUC tertinggi ($E8$ PASS)**, **Nested-CV BA tertinggi ($E9$)**, dan **rezim threshold yang terkonfirmasi oleh Uji Diagnostik Fase 1** (Jalur A Bayes-Optimal `~37%` atau Jalur B Teacher-Matched). | Memaksimalkan peluang mengejar skor puncak `0.70–0.815+` bila mekanisme kunci selaras dengan Jalur yang terdeteksi. |
| **Final Slot #2** | **Private 70% Minimax Shield (*Hedging*)** | Model dengan **Persentil ke-5 Private BA tertinggi ($E10$)**, **`Fold_AUC_SD` & `Brier` terendah ($E7$, $E10$)**, **Worst-Case Teacher-Sim BA tertinggi ($E11 \ge 0.90$)**, serta menggunakan **rezim threshold pelindung alternatif** (misal bila Slot #1 memakai `~37%`, Slot #2 memakai Prior `18.67%` atau Vertex `13.34%` — atau sebaliknya!). | Melindungi tim `pecutAI` dari *shake-down* 30% $\to$ 70% maupun ketidakpastian threshold guru penyelenggara! |

---

## 5. Template Laporan Evaluasi Pasca-Eksekusi (Output Wajib Pasca `EXP_018` & `EXP_019`)

Setiap selesai menarik artefak `.parquet` dari Kaggle Cloud, evaluasi WAJIB menghasilkan laporan standar berisi 6 bagian:
1. **Ringkasan Eksekutif Kartu Skor `E1`–`E12`** (berapa Gate PASS/FAIL).
2. **Tabel Pemenang Ablasi Imbalanced: Level Data (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `ADASYN`, `SMOTE-ENN/Tomek`) vs Level Model (`scale_pos_weight`+`max_delta_step`, `Penalty Cost`, `Focal`, `EasyEnsemble`, `BalanceCascade`, `Hybrid`)**.
3. **Tabel Perbandingan 6 Variasi CatBoost Tuned + Log Hyperparameter Optuna Terbaik**.
4. **Tabel Benchmark Penuh Lintas 5 Makro-Famili + Matriks Korelasi Diversitas & Bobot Nested Meta-Stacker**.
5. **Audit Kalibrasi Global & Segmented (`X8==0` vs `X8>0`) + Simulasi Risiko 30% Public vs 70% Private**.
6. **Rekomendasi Go/No-Go Berbasis Bukti** menuju fase berikutnya (dengan **0 submission otomatis**).
