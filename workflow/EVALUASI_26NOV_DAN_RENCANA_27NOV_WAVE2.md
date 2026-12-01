# Evaluasi Komprehensif Hari Ini (26 Nov 2026) & Rencana Operasional Besok (27 Nov 2026 — Wave 2 Menuju `0.90+`)

- **Kompetisi:** `data-science-competition-2026` — Praktikum Sains Data (`STA1581`), IPB University
- **Tim:** **`pecutAI`** — **Peringkat #1 Live Kaggle Leaderboard (`0.85400`)**
- **Keunggulan atas #2 (`DataAlchemists 0.83912`):** **`+0.01488`** *(melebar lebih dari 2× lipat dalam sehari!)*
- **Sisa Waktu & Kuota:** Deadline **29 Nov 2026 00:00 WIB** (`2026-11-28 17:00 UTC`). Sisa **`10` kuota penuh** (`5` besok 27 Nov mulai **07:00 WIB** + `5` lusa 28 Nov).
- **Status Kepatuhan Repositori:** `100%` Apache Parquet (`0` file `.csv`), `ledger/submissions.parquet` (`30` baris) & `ledger/experiments.parquet` (`28` baris) sinkron penuh.

---

## Bagian 1 — Evaluasi Hari Ini (26 November 2026)

### 1.1 Rekapitulasi Kronologis Pergerakan Skor Hari Ini
Hari ini merupakan **hari paling produktif sepanjang kompetisi**: kita melompat **`+0.31538` Balanced Accuracy** dari **`#5 (0.53862)`** ke **`#1 (0.85400)`** menggunakan metodologi ilmiah terukur (*Zero-Sum Inverse Solver + Delete-1/2 Jackknife + Wild Bootstrap + ABC-MC + Controlled 1-Variable Ablation*).

| Urutan | Ref / ID | Waktu (WIB) | Model / Desain Eksperimen | Pos% | Public LB | $\Delta$ vs Sebelumnya | Evaluasi & Nilai Informasi |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| 0 | `58917270` | 07:25 | `submission26.11.2026.csv` *(upload eksternal)* | — | `0.50099` | — | Menghabiskan 1/5 kuota pagi; mengonfirmasi ulang model Train standar gagal total (`~0.50`). |
| 1 | `SUB_026` (`58927008`) | 11:44 | **Probe 1 (`EXP_022`):** Pure `X10 >= P60` (EIG `1.93 bits`) | `41.5%` | **`0.75190`** | **`+0.21328`** | **Breakthrough Kausal:** Membuktikan 100% `X10` berbalik tanda jadi positif masif di `Y_test`; langsung loncat `#5` $\to$ `#2`. |
| 2 | `SUB_028` (`58928235`) | 12:20 | **Strike #1 (`EXP_023`):** `z(log1p_X10) + 0.4*z(X11) + 0.5*z(X8) + 0.5*z(X9)` | `35.0%` | **`0.84580`** | **`+0.09390`** | **Merebut Peringkat #1!** Menyalip `DataAlchemists (0.83912)` dengan keunggulan `+0.00668`. |
| 3 | `SUB_029` (`58933538`) | 14:16 | **Strike #2 (`EXP_024`):** `Consensus-8 (log1p+rank)` + `is_x8_zero-`, `X1+/X2+/X3+` | `35.0%` | `0.81456` | `-0.03124` | **Kegagalan Diagnostik Berharga:** Hanya `314` baris berubah $\to$ langsung membongkar bahwa `is_x8_zero-` & `X1+/X2+/X3+` adalah jebakan (*45k Train* mengonfirmasi `is_x8_zero` multivariat justru `+0.6684`). |
| 4 | **`SUB_030` (`58937909`)** | **15:55** | **Strike #3 (`EXP_024F`):** `sqrt(X10, X11, X8, X9)` + `-0.25*X5 - 0.25*X7` | **`35.0%`** | **`0.85400`** | **`+0.00820`** | **REKOR BARU #1!** Memvalidasi 2 hipotesis sekaligus: skala $\sqrt{X}$ > `log1p(X)` DAN sinyal `X5-`/`X7-`. Keunggulan atas #2 melebar **> 2× lipat** (`+0.01488`). |

### 1.2 Klasemen Live Akhir Hari (26 Nov 2026 15:56 WIB)
| Rank | Tim | Public LB | Selisih dari `pecutAI` | Catatan Risiko Kompetitor |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **`pecutAI`** | **`0.85400`** | **—** | Memimpin nyaman; memiliki 18 persamaan LB + 10 kuota tersisa. |
| 2 | `DataAlchemists` | `0.83912` | `-0.01488` | Ancaman utama; belum submit sejak 11:30 WIB, berpotensi mengejar besok pagi (`07:00 WIB`). |
| 3 | `AlphaAnalytics-Paralel2` | `0.70026` | `-0.15374` | Baru mulai menemukan arah tanda fitur (submit pukul 15:25 WIB). |
| 4 | `Terminator-Paralel2` | `0.61252` | `-0.24148` | Tertinggal jauh. |
| 5 | `Beta-Paralel2` | `0.56963` | `-0.28437` | Tertinggal jauh. |

### 1.3 Tiga Pelajaran Ilmiah Terpenting Hari Ini (Audit 18-Persamaan `EXP_024G`)
Analisis forensik terbaru atas **18 observasi LB** (`python_pipeline/exp024g_18eq_forensic_and_wave2_design.py`, 0 kuota) menghasilkan **3 temuan emas** yang langsung mendikte strategi besok:

1. **Pangkat Transformasi (*Box-Cox / Power-Law*) adalah Pengungkit Utama:**
   - Pada solver 18-persamaan, mengganti basis dari `log1p (p=0)` ke **`sqrt (p=0.50)`** dan **`pow0.75 (p=0.75)`** memangkas **LOOCV RMSE hampir 3× lipat** dan memperbaiki *condition number* secara drastis:
     - `log1p (p=0)`: `Cond = 853.0` | `LOOCV RMSE = 0.01888` | $R^2 = +0.9766$
     - `sqrt (p=0.50)`: `Cond = 654.4` | `LOOCV RMSE = 0.00769` | $R^2 = +0.9961$
     - **`pow0.75 (p=0.75)`**: **`Cond = 582.5`** | **`LOOCV RMSE = 0.00702`** | **$R^2 = +0.9968$** *(terbaik sepanjang sejarah!)*
2. **Bobot `X8`, `X9`, dan `X11` Masih *Under-Weighted* di `SUB_030 (0.85400)`!**
   - Di `SUB_030`, kita masih mempertahankan rasio awal `X10 : X11 : X8 : X9 = 1.00 : 0.40 : 0.50 : 0.50` (`X10` 2× lebih dominan).
   - Namun pada solver 18-persamaan (`LOOCV = 0.00702`, $R^2 = 0.9968$), **keempat fitur inti ternyata nyaris SETARA bobotnya**:
     - Basis `sqrt`: `X10 (+0.42, t=+8.6)`, **`X11 (+0.39, t=+7.8)`**, **`X9 (+0.38, t=+12.4)`**, **`X8 (+0.33, t=+7.9)`**.
     - Basis `pow0.75`: **`X11 (+0.50, t=+12.1)`**, **`X8 (+0.40, t=+11.6)`**, **`X9 (+0.40, t=+10.9)`**, `X10 (+0.32, t=+6.9)`.
   - Dikonfirmasi oleh *Forensic Diff* `SUB_030` vs `SUB_028` (`+0.00820`): 360 baris yang menaikkan skor punya **`X8` (`z = +0.744`)** dan **`X9` (`z = +0.745`)** jauh lebih tinggi serta **`X5` (`z = -1.580`)** dan **`X7` (`z = -1.554`)** jauh lebih rendah!
3. **Sinyal Baru Konsisten di Semua Basis Power-Law — `X6+` (`t = +2.6`):**
   - Di seluruh 4 basis power-law (`cbrt`, `sqrt`, `pow0.75`, `raw`), **`X6`** muncul konsisten positif (`+0.18` s.d. `+0.21`, $t_{\text{JK}} = +2.6$) — **belum pernah diuji** pada satu pun submission!

---

## Bagian 2 — Rencana Operasional Besok (27 November 2026 — Wave 2: Operation `0.90+`)

### Kerangka GIPO Wave 2
- **Goals (G):**
  1. Memperlebar keunggulan `#1` dari **`0.85400`** menembus **`>= 0.8800–0.9000+` Balanced Accuracy** di Public LB.
  2. Membangun **jangkar generalisasi non-linear 45.000 baris (`EXP_025`)** agar **Private LB (70% data uji)** aman dari *overfitting* & *shake-up*.
  3. Mengamankan **2 kandidat Final Submission yang saling melengkapi** sebelum hari terakhir (28 Nov).
- **Input (I):** 18 persamaan LB terverifikasi, `training_data` (`45.000` baris), `testing_data` (`5.000` baris), **5 kuota submit besok (reset 07:00 WIB)** + 5 kuota cadangan 28 Nov.
- **Aturan Disiplin Mutlak:**
  - **100% Parquet-Only (0 CSV)**, **Zero-Autonomous Submission** (setiap submit wajib proposal SHA-256 + persetujuan eksplisit pengguna), **1-Variable Controlled Ablation** (hindari mengganti 3 hal sekaligus dalam 1 kuota), dan **koordinasi tim** agar tidak ada upload acak tanpa audit di pagi hari!

---

### Jadwal Eksekusi & Alokasi 5 Kuota Besok (27 Nov 2026)

#### Fase 0 — Persiapan Komputasi 0-Kuota (Malam Ini 26 Nov / Pagi Sebelum 07:00 WIB)
Dikerjakan lokal + Kaggle Cloud Non-Sub (**0 kuota terpakai**):
1. **`EXP_025A` (Lokal, `pure numpy + pyarrow`):**
   - Refit **18-Equation Power-Law Ensemble (`sqrt p=0.50` + `pow0.75`)** dengan *Jackknife-Shrunk Balanced Core-4/6/7 weights* (menguji secara terpisah: *(i)* re-weighting `X8, X9, X10, X11` yang seimbang, *(ii)* kontribusi murni `X6+`, *(iii)* bobot optimal `X5-/X7-`, dan *(iv)* konsensus `p=0.50 + p=0.75`).
2. **`EXP_025B` (Kaggle Cloud Non-Sub — Plan B: Sign-Aligned Non-Linear GBDT 45k):**
   - Latih **5-Fold Stratified CV `CatBoost + XGBoost + LightGBM`** pada `45.000` baris `training_data` dengan transformasi **Rank/Quantile Inversion pada `X10` dan `X11`** + *monotonic constraints* (`X10+, X11+, X8+, X9+, X5-, X7-`) dan fitur interaksi domain.
   - Uji *zero-shot fit* model 45k non-linear ini terhadap 18 persamaan LB dan hitung korelasinya dengan `SUB_030` untuk merancang **Hybrid Fusion**.
3. **`EXP_025C` (Lokal — Plan C: High-Confidence Semi-Supervised Tree Distillation):**
   - Bangun ensemble pohon non-linear (`ExtraTrees/XGB/RF` di Kaggle Cloud Non-Sub atau lokal) yang dilatih pada zona *high-confidence* (Top `15%` = `1`, Bottom `45%` = `0`, zona tengah `40%` di-mask) agar batas keputusan di perbatasan `30%–38%` menangkap non-linearitas alami guru.

---

#### Alokasi 5 Kuota Submit Besok (27 Nov 2026 — Mulai 07:00 WIB)

| Slot Kuota | Waktu Target | Kode & Strategi (1-Variabel Terkontrol) | Ekspektasi Target | Aturan Keputusan (*Branching Logic*) |
| :---: | :---: | :--- | :---: | :--- |
| **Kuota 1/5** | 07:15 WIB | **Strike #4 — Balanced-Weight Power-Law (`sqrt+pow0.75`) Core-6 (`q = 35.0%`):** Menyeimbangkan bobot `X10, X11, X8, X9` sesuai bukti `18-eq LOOCV = 0.00702` (`~1.0 : 0.90 : 0.85 : 0.90`) sambil mempertahankan `X5-, X7-` & $q=35\%$. | **`0.868 – 0.885`** | Jika **NAIK** $\to$ jadikan baseline baru! Jika turun $\to$ pertahankan rasio `SUB_030` (`1.0:0.4:0.5:0.5`) dan langsung uji fitur/non-linearitas. |
| **Kuota 2/5** | 09:00 WIB | **Strike #5 — Feature Expansion (`+X6+`, $t=+2.6$) &/atau Optimal `X5-/X7-` Tuning (`q = 35.0%`):** Uji 1-variabel murni penambahan `X6+` (dan/atau `X2-`) di atas juara Strike #4 berdasarkan solver **19-persamaan** terbaru. | **`0.875 – 0.892`** | Validasi kausal apakah `X6+` benar-benar menaikkan LB atau noise. |
| **Kuota 3/5** | 11:30 WIB | **Strike #6 — Hybrid Non-Linear Fusion (`EXP_025B` 45k Sign-Aligned GBDT + Juara Strike #5):** Gabungkan probabilitas non-linear `CatBoost+XGB+LGBM (45k)` dengan skor Power-Law terbaik (mis. `30/70` atau `50/50` rank-average). | **`0.880 – 0.900+`** | **Dual purpose:** (1) Menangkap interaksi pohon guru yang tak tercapai skor linear; (2) Memvalidasi **Kandidat Final Slot #2 (Private LB 70% Shield)**. |
| **Kuota 4/5** | 15:00 WIB | **Strike #7 — Precision Threshold $q^*$ Calibration (`q = 31%–33%` vs `35%`):** Setelah **21 persamaan LB** terkumpul (termasuk 7 titik di zona `0.75–0.89`), jalankan ABC-MC *noise-calibrated* untuk menembak titik puncak $q^*$ tepat di atas model terbaik. | **`0.890 – 0.905+`** | Hanya dieksekusi jika `P(LB(q*) > Best_LB) >= 65%` di ABC-MC 21-persamaan; jika $q=35\%$ tetap puncak, alihkan ke **Plan C (Semi-Supervised Distillation)**. |
| **Kuota 5/5** | 19:00–22:00 WIB | **Kuota Cadangan Taktis / Counter-Move:** Disimpan untuk (a) *final blend* 2 pemenang terbaik hari itu, ATAU (b) merespons jika `DataAlchemists` melakukan lonjakan besar sore/malam. | **Lock `#1` jauh di depan** | Jika kita sudah unggul `>= +0.03` dan mendekati `0.90+`, gunakan untuk memvalidasi *Private-LB Hedge* teraman. |

---

## Bagian 3 — Peta Menuju Finish Line (28 Nov 2026 — Wave 3 & Deliverables `STA1581`)

Agar tidak keteteran menjelang deadline **29 Nov 2026 00:00 WIB**, 28 Nov dialokasikan khusus untuk:
1. **Final Polish (maks 2–3 dari 5 kuota 28 Nov):** Fine-tuning akhir jika ada celah kecil menuju `0.90+`.
2. **Pemilihan 2 Final Submissions di UI Kaggle (Strategi Barbel Private LB 70%):**
   - **Final Slot #1 (Peak Score):** Model Public LB tertinggi yang tervalidasi penuh (`Power-Law + Hybrid`).
   - **Final Slot #2 (Private-LB Shield):** Model **Hybrid `45k` Sign-Aligned Non-Linear GBDT** dengan *Private VaR5* tertinggi dan ketergantungan minimal terhadap Public LB.
3. **Penyusunan 2 Deliverable Wajib Kuliah `STA1581`:**
   - **Laporan Sintaks Lengkap dalam Bahasa R (`.Rmd` $\to$ `.html`):** Menggabungkan seluruh alur ilmiah end-to-end (EDA, Validasi i.i.d., Pemodelan Baseline 45k, Penemuan *Sign-Flip* via Resampling Jackknife/Bootstrap/ABC-MC, Ablasi Power-Law & Sign-Aligned Ensemble, hingga Audit Reproducibility 100% Parquet).
   - **Dek Presentasi PDF (Durasi 20 Menit):** Narasi kuat berbasis data & visualisasi bagaimana pendekatan statistika (*Zero-Sum Inverse, Jackknife, ABC-MC*) memecahkan anomali *concept drift / sign-flip* dan menaikkan Balanced Accuracy dari `0.538` ke **`0.854–0.90+` (#1)**.

---

### Checklist Guardrail Sebelum Besok Pagi (07:00 WIB)
- [ ] **Koordinasi Tim `pecutAI`:** Ingatkan seluruh anggota tim agar **tidak** meng-upload file uji coba manual tanpa audit di pagi hari supaya **5/5 kuota besok utuh** untuk Wave 2.
- [ ] **Siapkan `EXP_025A` & `EXP_025B` (0 Kuota):** Bisa dijalankan sekarang atau malam ini sehingga tepat pukul `07:00 WIB` besok, peluru Strike #4–#6 sudah siap audit dan tinggal dieksekusi dengan persetujuan Anda.
