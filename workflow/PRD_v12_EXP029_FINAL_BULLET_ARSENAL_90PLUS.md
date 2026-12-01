# PRD v12.0 — `EXP_029`: *Unified 5-Paradigm Final Bullet Arsenal* & Komparasi Menyeluruh Menuju `0.90+` (Public 30% + Private 70% Dominance)

- **Tanggal:** 27 November 2026 (14:00 WIB) — **H-1 Menuju Deadline Final (`29 Nov 2026 00:00 WIB`)**
- **Posisi Live:** **`#1 pecutAI (0.88666)`** (`+0.00463` di atas `#2 Terminator-Paralel2 0.88203`, `+0.04754` di atas `#3 DataAlchemists 0.83912`)
- **Amunisi Tersisa:** **`1 / 5` kuota cadangan hari ini (27 Nov)** + **`5 / 5` kuota penuh besok (28 Nov, reset 07:00 WIB)** = **`6` kuota**.
- **Aturan Mutlak:** `100%` Apache Parquet (`0` CSV), *Zero-Autonomous Submission*, *Zero Credential Leakage*, dan **nol *bruteforce* fitting ke 30% Public LB** (Fay-Herriot $\hat{A} = 0$ telah membuktikan fitting bobot linear tambahan ke 22 angka LB menurunkan 70% Private sebesar `-0.0266`!).

---

## 1. Kerangka GIPO (`Goals -> Input -> Process -> Output`)

- **Goals (G):**
  1. **Target Skor Public & Private:** Memperlebar keunggulan `#1` dari **`0.88666`** menembus **`>= 0.9000+` (`KS >= 0.80`)** — membesarkan jarak aman di atas `#2` dari `0.46 SD` menjadi **`>= 1.8 SD`** terhadap *shake-up* 30%/70%.
  2. **Stabilitas 70% Private LB:** Setiap calon peluru (*bullet*) wajib mengungguli atau menyamai `EXP_027B` pada **`45k` OOF AUC/Brier/ECE (LLN)**, **`Score PSI < 0.010`**, **`KS-Drift < 0.020`**, **`Sub-Population DRO`**, dan **`70% Private Stress-Test VaR5`** *sebelum* satu pun kuota dipakai!
  3. **Komparasi Objektif & Portofolio Barbel 2-Slot:** Membandingkan **6 calon peluru lintas paradigma** pada **8 dimensi metrik keras**, lalu mengunci **2 Final Submissions** optimal di UI Kaggle yang memaksimalkan $\mathbb{E}[\max(\text{BA}_{\text{priv}}^{(1)}, \text{BA}_{\text{priv}}^{(2)})]$.
  4. **Kelengkapan Deliverable Wajib `STA1581`:** Menyelesaikan **RMarkdown `.Rmd` $\to$ `.html` (bahasa R)** & **Presentasi PDF (20 menit)** pada 28 Nov sebelum 22:00 WIB.

- **Input (I):**
  - `training_data` (`45.000 × 13`) & `testing_data` (`5.000 × 12`) — `100%` Parquet, bit-exact 10-Fold Stratified CV (`seed = 1581`).
  - Output 10-Fold 7-Family `EXP_027` (`exp027_oof_probs.parquet` & `exp027_test_probs.parquet`) sebagai **Teacher Generasi-1** untuk *Confident Learning & Born-Again Self-Distillation*!
  - 22 observasi verified Kaggle LB (`SUB_009` s.d. `SUB_034`).

---

## 2. Arsitektur Komputasi `EXP_029` (*Unified 5-Paradigm Engine* — `0` Kuota)

```mermaid
flowchart TD
    S0["Input: 45k Train + 5k Test (50k Unsupervised X1..X9) + EXP_027 10-Fold OOF Teacher"] --> T1
    T1["STAGE 1 (Kaggle Cloud Non-Sub, 0 Kuota, ~8 mnt)\n1. Geometri Transduktif 50k (X1..X9 ONLY): GMM(K=6,12) Posteriors + Robust Mahalanobis + Local Density\n2. Confident Learning (Downweight Top 5% High-Loss Train Noise)\n3. Born-Again Self-Distillation (y_soft = 0.70*y_train + 0.30*p_OOF_E27)\n   -> 10-Fold B1A_Distilled (CB6, CB8, LGB, XGB, ET, RF, Spline-GAM, MLP)\n   -> 10-Fold B1B_Core_Distilled (X5,7,8,9 + Inverted-U)\n   -> 10-Fold B2_2D_Spline + Distilled Surface (X10, X11)"] --> T2
    T2["STAGE 2 (Lokal Pure numpy+pyarrow, 0 Kuota, <15 dtk)\n1. In-Fold Temperature / Platt Calibration per Famili (Optimalkan Brier/ECE 45k)\n2. Median-of-Means (Trimmed) Log-Odds Pooling (Sub-Gaussian Tail Concentration)\n3. Generate 6 Calon Peluru (Bullets B1..B6) + Audit Komparatif 8-Dimensi\n   (OOF AUC/Brier/ECE, PSI, KS-Drift, Sub-Pop DRO, RMSE22, Priv70 VaR5, Diff, Barbel E[max])"] --> T3
    T3["STAGE 3 (Eksekusi Besok 28 Nov — 5 Kuota Penuh + 1 Cadangan Hari Ini)\nPilih & Tembak Top Bullets 1-per-1 (Zero-Auto-Submit) -> Lock 2 Final Submissions"]
```

### Detail Teknis Stage 1 (`emanxaaa/sta1581-exp029-unified-5paradigm-distill`, Kaggle Cloud Non-Sub, `0` Kuota)
1. **Modul Geometri Transduktif `50.000` Baris (`X1..X9` ONLY — 0 Target Leakage):**
   - Fit `QuantileTransformer(normal)` + `GaussianMixture(n_components=6)` + `GaussianMixture(n_components=12)` + *Robust Mahalanobis distance* pada gabungan `50.000` baris `X1..X9` (`Train + Test`).
   - Menghasilkan 19 fitur geometri lokal (*cluster log-densities*, *entropy*, *mahalanobis*) yang membantu pohon/neural network menyusuri *low-density valleys* distribusi populasi sejati (`Train + Private 70%`).
2. **Modul *Confident Learning* + *Born-Again Self-Distillation* (`45.000` baris):**
   - Dari OOF `EXP_027` (`b1a_sota_ens`), hitung *per-row log-loss* $\ell_i = -[y_i\ln p_i + (1-y_i)\ln(1-p_i)]$.
   - *Sample weight* lembut (*Confident Learning*): baris 5% teratas *high-loss* (kandidat *label noise* historis) di-*downweight* ke `w_i = 0.25` (tidak dibuang total agar tetap stabil secara LLN!).
   - **Born-Again Soft Targets** ($\lambda = 0.30$): $y_{\text{soft}, i} = 0.70\,y_i + 0.30\,\hat{p}_{\text{OOF, E27}, i}$.
   - Latih **10-Fold Stratified CV** dengan regresi/cross-entropy target lunak (*LGBMRegressor/CrossEntropy*, *CatBoostRegressor(CrossEntropy)*, *XGBRegressor(reg:logistic)*, *ExtraTreesRegressor*, *RandomForestRegressor*, *Penalized Spline-GAM Logistic*, dan *RankGauss MLP*) untuk:
     - **`B1A_Distill`** (`X1..X9` + *Inverted-U FE* + *50k Geometry*)
     - **`B1B_Core_Distill`** (`X5, X7, X8, X9` + *Inverted-U FE*)
     - **`B2_Smooth_2D`** (`X10, X11` — *Distilled GBDT + 2D B-Spline Logistic*, bebas *clipping* OOF $\implies$ `PSI < 0.003`!)
3. **Output Stage 1 (100% Parquet, 0 CSV):**
   - `exp029_oof_probs.parquet` (`45.000` baris, seluruh famili mentah + *Born-Again Distilled*)
   - `exp029_test_probs.parquet` (`5.000` baris)

---

## 3. Enam Calon Peluru (*Final Bullet Arsenal*) yang Akan Dibandingkan Secara Head-to-Head

Semua 6 peluru dibuat sekaligus di Stage 2 (`0` kuota) dan diadu dalam **1 Matriks Komparatif 8-Dimensi** sebelum satu pun dikirim ke Kaggle:

| Kode Peluru | Paradigma Utama | Rumus / Arsitektur Inti | Peran Strategis (Public 30% vs Private 70%) |
| :--- | :--- | :--- | :--- |
| **Bullet #1** `B1_Vertex40_E27_Control` | *Control / Parabola Vertex* | Skor identik `EXP_027` (`0.88666`) pada vertex eksak **`q* = 40.0%`** (`2.000` pos). | **Ablasi murni 1-variabel threshold:** menguji apakah `42% -> 40%` langsung menambah `+0.002..+0.004` dengan `0` perubahan arsitektur. |
| **Bullet #2** `B2_BornAgain_Cal_MoM_40` | **Unified 5-Paradigm Peak** *(ML Distill + Kalibrasi + MoM + 50k Geo)* | *In-Fold Temperature-Calibrated* + ***Median-of-Means (Trimmed)*** Log-Odds dari `B1A_Distill` + `B1B_Distill` + `1.5*sqrt(X10,X11)` + `0.3*MM8 + 0.3*MM9` @ **`q* = 40.0%`**. | **Peluru Utama Tembus `0.90+`!** Menyelaraskan permukaan model dengan *smooth teacher ensemble* `Y_test` + konsentrasi ekor *sub-Gaussian*. |
| **Bullet #3** `B3_ExactBayes_B1_B2Spline_40` | **Pure Analytical Bayesian** *(Zero Heuristic Weights!)* | $\text{logit}\,P_{\text{cal,MoM}}^{\text{B1\_Distill}}(X_1..X_9) - \alpha\,\text{logit}\,P_{\text{cal}}^{\text{B2\_Spline}}(X_{10}, X_{11})$ @ **`q* = 40.0%`** (hanya 1 parameter $\alpha$ dari `45k`!). | **Jangkar *Private LB 70% Shield* paling murni:** nol interaksi manual, `PSI < 0.002`, kandidat ideal **Final Slot #2** (*Barbel*). |
| **Bullet #4** `B4_SynAND_JS_Shrunk_40` | **Empirical Bayes / James-Stein + Synergistic AND** | **Bullet #2** + *James-Stein Shrunk* `Syn_AND(B1, B2)` (`Prod(B1,B2) + Min(B1,B2)`, satu-satunya sinyal multivariat $t_{\text{JK}} = +2.61$) @ **`q* = 40.0%`**. | Menguji 1-variabel murni kontribusi sinergi non-linear antar-blok dengan penyusutan Stein anti-overfit. |
| **Bullet #5** `B5_DRO_SubPop_Minimax_40` | **Distributionally Robust Optimization (`DRO`)** | Konsensus `50%` `EXP_029 Born-Again Cal-MoM` + `50%` `EXP_027` yang dioptimalkan memaksimalkan **Worst-Case Sub-Population BA** lintas 6 segmen (`X8==0`, `X8>0`, `X5==1`, `X5<1`, `X7==1`, `Q1..Q4 X10`) @ **`q* = 40.0%`**. | **Anti-Shake-Up Terkuat:** menjamin nol "titik buta" jika proporsi segmen di 70% Private sedikit bergeser dari 30% Public. |
| **Bullet #6** `B6_GrandMoM_Adaptive_Final` | **Post-Live Adaptive Grand Consensus** *(Dibangun besok siang setelah Bullet #2/#4/#5 scored!)* | *Median-of-Means* dari 2–3 Bullet terbaik pasca-verifikasi 25-persamaan + kalibrasi akhir $q^* \in \{39\%, 40\%, 41\%\}$. | Peluru penutup untuk mengunci puncak absolut `>= 0.905+` dan merespons pergerakan `Terminator-Paralel2` di hari terakhir. |

---

## 4. Matriks Evaluasi Komparatif 8-Dimensi (Wajib Diluluskan Sebelum Submit!)

Setiap Bullet `B1..B5` akan dibandingkan dalam **1 tabel pemeringkatan objektif** (`exp029_bullet_comparison.parquet`, `0` CSV):

| # | Dimensi Evaluasi | Hard Gate / Kriteria Lulus | Tujuan Proteksi |
| :-: | :--- | :--- | :--- |
| 1 | **`45k` OOF AUC, Brier, LogLoss, ECE** | `B1A_Distill OOF AUC >= EXP_027` & `ECE < 0.004` | Jaminan **LLN** sejati ($N = 45.000$) |
| 2 | **`Score PSI (Train 45k vs Test 5k)`** | **`< 0.010`** (target `< 0.004`) | Zero OOD shift pada seluruh 5.000 Test |
| 3 | **`KS-Drift (Train 45k vs Test 5k)`** | **`< 0.020`** (target `< 0.015`) | Stabilitas distribusi penuh |
| 4 | **`Sub-Population DRO Audit`** | *Worst-Stratum Delta* $\ge -0.005$ di semua 6 segmen (`X8==0`, `X5==1`, `X7==1`, dll.) | Ketahanan pergeseran sub-populasi 70% Private |
| 5 | **`22-Eq Zero-Shot RMSE & Exact Ordering`** | `Ord = YES` (`0.8867 > 0.8792 > 0.8540 > 0.8491 > 0.8458 > 0.7519`) | Konsistensi historis tanpa overfit |
| 6 | **`70% Private Stress-Test Mean BA & VaR5`** | `PrivMean >= 0.889` & `PrivVaR5 >= 0.878` | Minimisasi risiko *tail* di 70% Private |
| 7 | **`Margin Disagreement SD` di Zona `37%–43%`** | Lebih kecil dari `EXP_027` (efek *Born-Again + MoM*) | Stabilitas baris perbatasan |
| 8 | **`2-Slot Barbel Portfolio E[max Priv]`** | Memilih pasangan `(Slot #1, Slot #2)` berbeda `3%–8%` baris dengan $\mathbb{E}[\max]$ & `P(>=0.90)` tertinggi | Optimasi aturan resmi 2 final submission Kaggle |

---

## 5. Jadwal Eksekusi Terukur (Sore Ini 27 Nov & Hari Final 28 Nov)

| Waktu | Tahap | Kuota | Aksi & Branching Logic |
| :--- | :--- | :---: | :--- |
| **Hari Ini (27 Nov, 14:05 WIB)** | **Build & Run `EXP_029_CLOUD` + `LOCAL` Komparasi 6 Bullet** | **`0`** | Latih *Confident Learning + Born-Again Distilled + 50k Geometry + Calibrated MoM* di Kaggle Cloud (~8 mnt), lalu cetak **Tabel Komparasi 8-Dimensi seluruh 6 Bullet** di lokal! |
| **Hari Ini Sore/Malam (Opsional)** | **Kuota Cadangan `5/5` (27 Nov)** | `0` atau `1` | Hanya dipakai jika Bullet #2 mencetak skor lokal melesat jauh **atau** `Terminator-Paralel2` menyalip `0.88666`. Jika aman di `#1`, boleh uji **Bullet #2** malam ini untuk langsung dapat persamaan ke-23! |
| **Besok Pagi (28 Nov, 07:15–11:00 WIB)** | **Adu Live Top 3 Bullet (`B2`, `B4`/`B5`, `B3`)** | **`3 / 5`** | Kirim 1-per-1 dengan persetujuan Anda (setiap hasil langsung memperbarui kalibrasi 23–25 persamaan!). |
| **Besok Siang (28 Nov, 13:00–17:00 WIB)** | **Bullet #6 (`GrandMoM Final`) + Counter-Move** | **`2 / 5`** | Tembakan puncak `0.90+` & cadangan penutup terhadap manuver terakhir lawan. |
| **Besok Sore/Malam (28 Nov, 17:00–22:00 WIB)** | **Final Lock + Deliverables Wajib `STA1581`** | **`0`** | 1. Centang **2 Final Submissions (Barbel Strategy)** di UI Kaggle.<br>2. Kompilasi **Laporan RMarkdown `.Rmd` $\to$ `.html` (bahasa R, 100% Parquet)**.<br>3. Finalisasi **Dek Presentasi PDF (20 menit)**. |

---

## Output (O) & Persetujuan Eksekusi
- Klik **Proceed** atau balas **`eksekusi`** untuk langsung menjalankan **Stage 1 (`EXP_029_CLOUD` di Kaggle Cloud — `0` kuota)** dan **Stage 2 (`EXP_029_LOCAL` — Matriks Komparasi Lengkap 6 Calon Peluru di 8 Dimensi — `0` kuota)** sekarang! Tidak ada satu pun kuota submit yang akan disentuh sebelum Anda meninjau tabel perbandingan lengkap dan menyetujui peluru mana yang ditembakkan.
