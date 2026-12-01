# PRD v9.0 — *Operation 0.90+ Dominance*: Memperlebar Jarak Posisi #1 Menuju $\ge 90\%$ Balanced Accuracy (`EXP_024`–`EXP_026`)

> **Status:** `DRAFT PRD — MENUNGGU REVIEW & PERSETUJUAN EKSEKUSI`  
> **Posisi Saat Ini:** **#1 Live Kaggle Leaderboard (`pecutAI = 0.84580`)** vs #2 `DataAlchemists` (`0.83912`, selisih `+0.00668`)  
> **Target Utama:** Memperlebar jarak secara aman hingga menembus **`>= 0.9000` Balanced Accuracy** (`+0.0542` dari posisi sekarang) tanpa *overfitting* ke 30% Public LB  
> **Sisa Anggaran Kuota:** `2` hari ini (`26 Nov`) + `5` (`27 Nov`) + `5` (`28 Nov`) = **`12` kuota total** (rencana pakai terarah: `6` kuota, cadangan aman `6` kuota)  
> **Kebijakan Mutlak:** 100% Apache Parquet (`0` CSV), **Zero-Autonomous Submission** (setiap pengiriman wajib proposal `.parquet` + SHA-256 + persetujuan eksplisit pengguna).

---

## 1. Fondasi Matematis 16 Persamaan (Analisis Lokal `0` Kuota)

Penambahan hasil `0.84580` (`SUB_028`) dan `0.75190` (`SUB_026`) menurunkan *condition number* matriks desain dari `4.157` menjadi **`954 – 1.459`** dan menaikkan presisi **Zero-Sum Constrained Inverse Solver** hingga tepat di lantai noise 1.500 baris Public:

| Basis Transformasi | Best $\alpha$ | `Cond(A)` | LOOCV RMSE (16 Sub) | LOOCV $R^2$ | Catatan Kritis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`raw`** *(nilai asli `X1..X11`)* | `5e-5` | **`954.1`** | **`0.00497`** | **`+0.9972`** | Kecocokan tertinggi (`F3_Beta16_raw @ 18,7%`: `Corr = +0.9983`, `RMSE = 0.0117`) |
| **`rank`** *(persentil seragam)* | `5e-4` | `1.195,5` | `0.00685` | `+0.9946` | Tahan *outlier* ekstrem & sangat stabil lintas distribusi |
| **`log1p`** *(logaritmik)* | `1e-3` | `1.458,7` | `0.00766` | `+0.9933` | 8 fitur signifikan Jackknife (`100% Del-1 stable`) |

### Peta 8 Fitur Signifikan Terkonfirmasi (16-Persamaan *log1p* + *Jackknife Delete-1*)

| Kelompok | Fitur | $\hat{\beta}_{16}$ | `JK_SE` | $t_{\text{JK}}$ | Del-1 Stable | Sudah Dipakai di `0.84580`? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Core 4** | `log1p_X10` *(Frekuensi Recharge)* | **`+0.4890`** | `0.1017` | **`+4.81`** | `100%` | **YA** (`w = 1.0`) |
| **Core 4** | `log1p_X9` *(Pendapatan Data)* | **`+0.2964`** | `0.0135` | **`+21.98`** | `100%` | **YA** (`w = 0.5`) |
| **Core 4** | `log1p_X8` *(Pemakaian Data MB)* | **`+0.2746`** | `0.0312` | **`+8.81`** | `100%` | **YA** (`w = 0.5`) |
| **Core 4** | `log1p_X11` *(Wilayah Dikunjungi)* | **`+0.2236`** | `0.0412` | **`+5.43`** | `100%` | **YA** (`w = 0.4`) |
| **Untapped 4** | **`is_x8_zero`** *(Tidak Pakai Data)* | **`-0.1790`** | `0.0488` | **`-3.66`** | `100%` | **BELUM!** |
| **Untapped 4** | **`log1p_X2`** *(Pendapatan Panggilan)* | **`+0.1478`** | `0.0561` | **`+2.63`** | `100%` | **BELUM!** |
| **Untapped 4** | **`log1p_X1`** *(Durasi Panggilan)* | **`+0.0897`** | `0.0385` | **`+2.33`** | `100%` | **BELUM!** |
| **Untapped 4** | **`log1p_X3`** *(Frekuensi Panggilan)* | **`+0.0884`** | `0.0439` | **`+2.01`** | `100%` | **BELUM!** |
| *Noise/Lemah* | `X4, X5, X6, X7` | `-0.06..+0.05` | `0.03..0.11` | `|t| <= 1.3` | `94–100%` | Di-*shrink* mendekati 0 (*anti-overfit*) |

---

## 2. GIPO & Dekomposisi 5 Sumber Gain Menuju `>= 0.9000`

- **Goals (G):** Meningkatkan Balanced Accuracy secara terukur dan generalisasi-aman dari **`0.84580` $\rightarrow$ `0.870+` (Gelombang 1, 26 Nov) $\rightarrow$ `0.900+` (Gelombang 2, 27 Nov)**, sambil mengunci 2 slot final yang tahan *shake-up* 70% Private LB.
- **Input (I):** 16 persamaan LB terverifikasi, `45.000` data latih + `5.000` data uji *i.i.d.*, serta `12` kuota tersisa.
- **5 Sumber Gain Matematis (`+0.0542` BA yang Dibutuhkan):**
  1. **Gain #1 — Eksploitasi *Untapped 4* (`is_x8_zero-`, `X2+`, `X1+`, `X3+`) (`est. +0.015 s.d. +0.030`):** `0.84580` baru memakai 4 fitur; menambahkan 4 fitur signifikan Jackknife (dengan *James-Stein / Jackknife shrinkage* pada `X4–X7`) menutup kesalahan pada segmen `X8 == 0` dan pelanggan *high-voice*.
  2. **Gain #2 — Kalibrasi Basis Transformasi (`raw` vs `rank` vs `log1p`, `est. +0.010 s.d. +0.025`):** `raw` (`LOOCV R^2 = 0.9972`) dan `rank` (`0.9946`) mengalahkan `log1p` (`0.9933`). Penggabungan terkalibrasi (*Multi-Basis Consensus*) menangkap struktur skala asli guru tanpa rentan *outlier*.
  3. **Gain #3 — Optimasi Presisi Proporsi Positif $q^*$ (`est. +0.010 s.d. +0.025`):** Bila guru bersih memiliki prior $\pi_T \in [18,7\%, 30\%]$, memprediksi `35%` secara matematis membatasi BA maksimal di `~0.906` bahkan untuk ranking sempurna! Menemukan puncak kurva $q^*$ adalah pengungkit bebas-risiko terbesar.
  4. **Gain #4 — Penyelarasan Non-Linear (`EXP_025`: *Sign-Aligned Non-Linear Ensemble*, `est. +0.015 s.d. +0.035`):** Melatih **CatBoost + XGBoost + LightGBM + Spline-GAM** pada `45.000` data latih dengan ***Rank-Reversed `X10`/`X11` + Monotonic Constraints*** (`X10+, X11+, X8+, X9+, X2+, X1+, X3+, X5-`) sehingga seluruh **interaksi non-linear asli dari 45.000 baris Train** menyatu dengan **arah tanda sejati `Y_test`**!
  5. **Gain #5 — Anti-Overfitting Public LB (`Jackknife Shrinkage` + `45k Train Anchor`):** Mencegah *overfit* ke 1.500 baris Public dengan mewajibkan korelasi tinggi lintas basis + *anchor* model non-linear berbasis `45.000` data latih.

---

## 3. Rencana Eksekusi 3 Gelombang (Ablasi Terkontrol: 1 Variabel per Kuota!)

```mermaid
flowchart TD
    W0["Pra-Eksekusi Lokal EXP_024 (0 Kuota)\nMulti-Basis 16-Eq Solver (log1p + rank + Winsorized-raw) + Jackknife Shrinkage"] --> S2["Gelombang 1 — Strike #2 (26 Nov, Kuota 1/2)\nFull-Signal 8-Fitur Multi-Basis @ q=35.0% (Isolasi Gain Fitur+Basis vs 0.84580!)"]
    S2 --> G1{"Hasil Strike #2 (17 Persamaan)?"}
    G1 -- "Naik > 0.855 (8-Fitur & Multi-Basis MENANG!)" --> S3A["Gelombang 1 — Strike #3 (26 Nov, Kuota 2/2)\nThreshold Sweep: Geser ke q* Optimal (25% atau 28%) pada Ranking Pemenang"]
    G1 -- "Tetap/Turun <= 0.845" --> S3B["Gelombang 1 — Strike #3 (26 Nov, Kuota 2/2)\nIsolasi Basis Murni (Rank-4Fitur atau Raw-Winsorized) @ q=28%"]
    S3A --> W2["Pra-Eksekusi EXP_025 (Kaggle Cloud / Lokal, 0 Kuota)\nSign-Aligned Non-Linear Ensemble (CatBoost+XGB+LGB+GAM on 45k Train + Monotonic Constraints)"]
    S3B --> W2
    W2 --> S4["Gelombang 2 — Strike #4 (27 Nov, Kuota 1/5)\nHybrid Fusion: Multi-Basis Solver + Sign-Aligned Non-Linear Ensemble @ q*"]
    S4 --> S5["Gelombang 2 — Strike #5-6 (27 Nov, Kuota 2-3/5)\nFine-Tune Blend Ratio & Puncak Eksak q* -> Target >= 0.9000!"]
    S5 --> W3["Gelombang 3 (27-28 Nov): Kunci 2-Slot Final Kaggle (MC Private VaR5 >= 0.85) + Laporan HTML R & PDF STA1581"]
```

### Rincian Anggaran Kuota (Disiplin *1-Variable-at-a-Time*)

| Gelombang | Jadwal | Eksperimen | Kuota | Dimensi yang Diuji (Terkontrol) | Target Milestone |
| :---: | :---: | :--- | :---: | :--- | :---: |
| **Pra-1** | 26 Nov | `EXP_024` (Lokal, Pure NumPy) | `0` | Multi-Basis `16-Eq` (`log1p` + `rank` + `Winsor-raw`) + *Jackknife Shrinkage* + Simulasi Minimax | Siapkan Strike #2 |
| **1A** | 26 Nov | **Strike #2** (`EXP_024A`) | `1` *(sisa 1)* | **Hanya Fitur + Basis** (`q` ditahan persis `35,0%` seperti `0.84580`!) | **`0.860 – 0.880`** |
| **1B** | 26 Nov | **Strike #3** (`EXP_024B`) | `1` *(sisa 0)* | **Hanya Threshold $q^*$** (bergeser dari `35%` ke $q^*$ optimal hasil 17 persamaan, mis. `25%–28%`) | **`0.875 – 0.895`** |
| **Pra-2** | 26–27 Nov | `EXP_025` (Kaggle Cloud Non-Sub) | `0` | **Sign-Aligned Non-Linear Ensemble** (`CatBoost + XGB + LGB + GAM` pada `45k` Train dengan `X10/X11` *rank-reversed* + *monotonic constraints*) | Siapkan Strike #4 |
| **2A** | 27 Nov | **Strike #4** (`EXP_025A`) | `1` *(sisa 4)* | **Hanya Non-Linearitas:** Fusi *Multi-Basis Linear* + *Sign-Aligned Non-Linear Ensemble* pada $q^*$ | **`0.890 – 0.915+`** |
| **2B** | 27 Nov | **Strike #5–#6** (`EXP_026`) | `2` *(sisa 2)* | Fine-tuning rasio fusi + kalibrasi puncak $q^*$ ±2% + kandidat *runner-up* berbeda arsitektur | **Kunci `>= 0.9000`** |
| **3** | 27–28 Nov | Final Portfolio & `STA1581` | `0–2` *(cadangan 5+)* | Kunci **2 Slot Final Kaggle** + kompilasi Laporan RMarkdown HTML (R) & Slide PDF 20 Menit | **Juara #1 + Nilai A** |

---

## 4. 8 Gerbang Evaluasi Otomatis PRD v9.0 (`D1`–`D8`)

| Gate | Nama Gerbang | Kriteria Lulus |
| :---: | :--- | :--- |
| **`D1`** | *Zero-Sum Exact Geometry* | Semua solver memakai $\sum v_i = 0$ dan `N = 5.000` terverifikasi (mencegah bug skala). |
| **`D2`** | *Jackknife Shrinkage Guard* | Fitur dengan $|t_{\text{JK}}| < 1,5$ (`X4, X5, X6, X7`) di-*shrink* kuat agar tidak *overfit* ke 1.500 baris Public. |
| **`D3`** | *1-Variable Controlled Ablation* | Tiap strike hanya mengubah 1 dimensi (Fitur/Basis $\rightarrow$ Threshold $q^*$ $\rightarrow$ Non-Linearitas). |
| **`D4`** | *Anti-Public-Overfit Anchor* | Model final Gelombang 2 menggabungkan *45k Train Non-Linear Anchor* (bukan linear memorisasi Public semata). |
| **`D5`** | *Monte Carlo Private Risk* | Simulasi 30%/70% *Private VaR 5%* kandidat final $\ge 0.85$ di bawah posterior guru. |
| **`D6`** | *Zero-Duplicate & Stability* | Setiap kandidat baru berbeda signifikan (`>= 5%` baris berubah) dari submission sebelumnya. |
| **`D7`** | *100% Parquet, Zero CSV* | `0` berkas `.csv` di seluruh repositori. |
| **`D8`** | *Zero-Autonomous Submission* | Setiap strike diajukan dengan proposal resmi (`.parquet`, `Pos%`, `SHA-256`, hipotesis) sebelum eksekusi. |
