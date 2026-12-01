# PRD v8.0 — Integrasi *Monte Carlo*, *Bootstrapping*, dan *Jackknife* (`EXP_022`)

> **Status:** `DRAFT PRD — MENUNGGU REVIEW & PERSETUJUAN EKSEKUSI`  
> **Tanggal:** 26 November 2026 (`08:46 WIB` — Kuota harian Kaggle sudah reset: **`5/5` utuh hari ini**, total **`15` kuota** untuk 26–28 Nov)  
> **Integrasi:** Memperkuat **PRD v7.1** (*D-Optimal Sequential Teacher-Discovery*) dengan kerangka inferensi statistik *resampling* dan simulasi *Monte Carlo* sebelum memakai kuota submit.  
> **Kebijakan Mutlak:** 100% Apache Parquet (`0` CSV), **Zero-Autonomous Submission**, seluruh eksperimen validasi lokal memakai `0` kuota Kaggle.

---

## 1. Evaluasi Jujur: Di Mana *Monte Carlo*, *Bootstrapping*, dan *Jackknife* Membantu (vs Tidak Membantu)?

### A. Batasan Realistis (Yang TIDAK Bisa Dilakukan)
- Ketiganya **tidak menciptakan sinyal prediktif baru** yang absen dari 11 fitur `X1..X11`, dan **tidak secara ajaib mengubah korelasi negatif** antara OOF lokal dan Public LB tanpa data baru (probe ortogonal).
- Memakai *bootstrap/MC* hanya pada label `Y_train` saja (seperti asumsi lama bahwa `Y_test ~ Y_train`) akan tetap bias bila *ground truth* `Y_test` mengikuti model guru yang berbeda.

### B. 3 *Locus* Masalah Kritis di Mana Ketiganya SANGAT Membantu Kita Sekarang

| Metode | *Locus* Masalah Spesifik Saat Ini | Formulasi & Mekanisme Integrasi | Dampak Langsung ke Keputusan & Performa |
| :--- | :--- | :--- | :--- |
| **1. Jackknife** (*Delete-1*, *Delete-2*, & *Leave-One-Fold-Out*) | **Locus 1 — Stabilitas & Leverage *Inverse LB Solver*** (`S = 14` persamaan, `Cond = 4.157`, 1 titik leverage ekstrem `SUB_021` `0.47582`). | $\widehat{\text{SE}}_{\text{JK}} = \sqrt{\frac{S-1}{S}\sum_{i=1}^S (\hat{\theta}_{(-i)} - \bar{\theta}_{(\cdot)})^2}$, *Delete-2* ($\binom{14}{2}=91$ subset), dan *Influence / Cook-like Leverage* per submission; serta *Leave-One-Fold-Out Jackknife* untuk bobot 72-model `EXP_020C`. | **Membongkar artefak leverage!** Menjawab tegas apakah sinyal `X10 > 0` (+0.216) konsisten di 91 subset *delete-2*, atau hanya produk 1 titik ekstrem (`SUB_021`). |
| **2. Bootstrapping** (*Stratified Row*, *Wild/Rademacher Residual*, & *Ensemble Epistemic*) | **Locus 2 — Ketidakpastian Inferensial Sampel Kecil ($S=14$) & *Epistemic Uncertainty* per Baris Test (`5.000` baris)** | 1. **Wild/Rademacher Bootstrap ($B=1.000$):** $b^{*(r)} = \hat{b} + \hat{e} \odot \eta^{(r)}$ ($\eta_i \in \{-1,+1\}$) untuk *95% CI* $\beta_{\text{LB}}$ pada $S=14$ heteroskedastik.<br>2. **Stratified Bootstrap ($B=500$):** *95% CI* $\beta_{\text{Train}}$ & *Bootstrap-Smoothed Threshold*.<br>3. **Meta-Ensemble Bootstrap:** $\hat{\sigma}_{\text{epistemic}}(x_i) = \text{SD}_b(\hat{p}_i^{(b)})$ untuk 5.000 baris uji. | 1. Membandingkan *95% CI* $\beta_{\text{Train}}$ vs $\beta_{\text{LB}}$ secara sah secara statistik.<br>2. Mengidentifikasi baris uji paling ragu (*high epistemic variance*) di pita `13%–37%` yang rawan membalik skor LB. |
| **3. Monte Carlo** (*ABC Posterior*, *False-Positive Calibration*, *EIG Power Analysis*, & *2-Slot Portfolio*) | **Locus 3 — Validasi Hipotesis Guru (0 Kuota!), Desain Probe Berdaya Pisah Tertinggi, & Proteksi *Shake-Up* 30%/70%** | 1. **ABC-MC ($R=2.000$ simulasi × 6 Hipotesis Guru):** Bangkitkan $Y_{\text{test}}^*$ + 1.500 baris Public acak $\rightarrow$ hitung $P(\text{RMSE}_{\text{sim}} \le \epsilon \mid H_k)$ & **False Positive Rate** solver (`P(solver klaim X10>0 | H_train)`).<br>2. **MC Power & Expected Information Gain (EIG):** Simulasikan *90% Prediction Interval* skor LB tiap probe kandidat di bawah semua $H_k$ $\rightarrow$ pilih probe dengan **EIG tertinggi**!<br>3. **Posterior-Weighted MC 2-Slot Portfolio ($R=5.000$):** Optimalkan $\mathbb{E}_{H \sim \text{Post}}[\max(\text{BA}_1, \text{BA}_2)]$ & $\text{VaR}_{5\%}$ pada Private 70%. | 1. **Mencegah buang kuota:** Sebelum submit Probe #1 (`Q3_X10`), kita tahu persis daya uji (*statistical power*) dan risiko *false positive* solver.<br>2. **Perbaikan total simulasi Private 70%:** Tidak lagi bias memakai `Y_train`, melainkan *posterior-weighted* atas hipotesis yang cocok dengan 14 skor LB aktual! |

---

## 2. GIPO Framing (`EXP_022`)

- **Goals (G):**
  1. Memverifikasi secara matematis (dengan `0` kuota Kaggle) hipotesis guru mana yang konsisten dengan 14 skor LB historis, apakah sinyal `X10 > 0` bukan *false positive* kolinearitas, dan probe mana yang memiliki *Expected Information Gain (EIG)* tertinggi untuk 1–2 kuota pertama hari ini (26 Nov).
  2. Memetakan *epistemic uncertainty* 5.000 baris uji dan membangun *Posterior-Weighted Monte Carlo 2-Slot Portfolio Optimizer* untuk keputusan final 27–28 Nov.
  3. Menghasilkan modul *resampling* reproduksibel (100% `.parquet`) yang sekaligus menjadi fondasi metodologis kuat untuk laporan `STA1581`.
- **Input (I):**
  - `data/training_data_tugas_praktikum_DataScience.parquet` (`45.000 × 13`) & `testing_data` (`5.000 × 12`).
  - 14 berkas submission historis terverifikasi + skor Public LB resmi (`0.47582` s.d. `0.53862`).
  - Matriks OOF/Test 72 model dasar (`oof_exp_020a`, `oof_exp_020b`, `oof_predictions_exp_017`, `oof_exp_020c`).
  - 4 kandidat probe D-Optimal PRD v7.1 (`Q3_X10`, `Q1_X8==0`, `Q2_X9`, `Q4_X2`) + 3 kandidat tambahan (`Q5_X6_SMS`, `Q6_X4_WorkHr`, `Q7_X5_OnNet`, plus komplemen/band).
- **Process (P):** 4 Modul berurutan (`EXP_022A` s.d. `EXP_022D`) berbasis NumPy murni (`< 60` detik eksekusi lokal, `0` kuota Kaggle).
- **Output (O):** 6 artefak `.parquet` audit + papan rekomendasi probe #1 berbasis EIG + 8 Gerbang Evaluasi Otomatis (`R1`–`R8`).

---

## 3. Spesifikasi Teknis 4 Modul (`EXP_022`)

```mermaid
flowchart TD
    IN["Input: 14 Verified LB Submissions + Train/Test Parquet + 72-Model EXP_020C"] --> M1["Modul 1 (EXP_022A): Jackknife Audit\nDelete-1 (14) & Delete-2 (91) + Leverage + LOFO Meta-Weights"]
    IN --> M2["Modul 2 (EXP_022B): Multi-Level Bootstrap\nStratified Train (500x) + Wild/Rademacher LB (1000x) + Epistemic SD (5000 Test)"]
    IN --> M3["Modul 3 (EXP_022C): Monte Carlo ABC & EIG\n2000x Sim x 6 Teacher Hypotheses -> Posterior + FPR + Probe EIG & 90% PI"]
    M1 --> G["8 Automated Resampling Gates (R1-R8)"]
    M2 --> G
    M3 --> G
    G --> M4["Modul 4 (EXP_022D): Decision Output\n1. Ranked Next-Probe Proposal (Max EIG, 0 Auto-Submit)\n2. Posterior-Weighted MC 2-Slot Final Portfolio Optimizer"]
```

### Modul 1 — Jackknife Stability & Leverage Engine (`EXP_022A`)
1. **Delete-1 Jackknife ($14$ fit)** & **Delete-2 Jackknife ($\binom{14}{2} = 91$ fit)** pada *Zero-Sum Constrained Inverse Solver* (`Intercept = 0`, $\alpha \in \{10^{-4}, 10^{-3}, 10^{-2}\}$):
   - Output per fitur: `Beta_Full`, `JK_Bias`, `Beta_BiasCorrected`, `JK_SE`, `t_JK`, `SignStable_Del1_%`, `SignStable_Del2_%`.
2. **Per-Submission Influence Audit:** Hitung $\|\hat{\beta}_{(-i)} - \hat{\beta}\|_2$ dan $|\hat{\beta}_{(-i),\text{X10}} - \hat{\beta}_{\text{X10}}|$ untuk tiap submission $i = 1..14$ guna mengukur dominasi leverage `SUB_021` (`0.47582`).
3. **Leave-One-Fold-Out (LOFO) Jackknife pada `EXP_020C`:** Mengukur `JK_SE` dan stabilitas peringkat bobot meta-ensemble lintas 5 fold.

### Modul 2 — Multi-Level Bootstrapping Engine (`EXP_022B`)
1. **Stratified Row Bootstrap ($B = 500$) pada `training_data`:** Menghitung *95% Percentile & BCa-approx CI* untuk $\beta_{\text{Train}}$ (12 fitur) serta *Bootstrap-Smoothed Threshold* untuk Balanced Accuracy.
2. **Wild / Rademacher Residual Bootstrap ($B = 1.000$) pada Sistem Invers 14 Persamaan:**
   - Karena $S = 14$ kecil dan varians noise Public LB bergantung pada `Pos%` (heteroskedastik), *Wild Bootstrap* (Wu 1986; Mammen 1993) jauh lebih sah daripada *pairs bootstrap* biasa (yang sering menghasilkan matriks singular ketika `SUB_021` tidak terambil!).
   - Menghitung **95% CI untuk $\beta_{\text{LB}}$** dan **probabilitas bootstrap $P(\beta_{\text{LB}, j} \cdot \beta_{\text{Train}, j} < 0)$** (probabilitas pembalikan tanda sejati!).
3. **Epistemic Uncertainty Bootstrap pada 5.000 Baris Test:** Resampling 72 model dasar ($B = 200$) untuk memperoleh $\hat{\sigma}_{\text{epistemic}}(x_i)$ per pelanggan uji $\rightarrow$ membandingkan ketidakpastian rata-rata di Pita `0–13%`, `13–37%`, dan `37–100%`.

### Modul 3 — Monte Carlo ABC, *False-Positive Calibration* & *Expected Information Gain* (`EXP_022C`)
Simulasikan $R = 2.000$ realisasi *Test Ground Truth* ($5.000$ baris) + potongan acak **30% Public (`1.500` baris) & 70% Private (`3.500` baris)** di bawah **6 Hipotesis Guru ($\mathcal{H}_0 \text{ s.d. } \mathcal{H}_5$)**:
- **`H0_Random`:** Label acak independen ($\pi = 0,1867$).
- **`H1_Train_Probabilistic`:** $Y_i^* \sim \text{Bernoulli}(\hat{p}_{i,\text{EXP020C}})$ (label mengikuti distribusi `training_data` secara persis).
- **`H2_Noiseless_Standard_Teacher`:** $Y_i^* = \mathbb{I}(\hat{p}_{i,\text{EXP020C}} \ge t_{\pi})$ (guru bersih searah Train).
- **`H3_Flipped_X10_X11_Teacher`:** Probabilitas mengikuti skor linear Train dengan tanda `X10` & `X11` dibalik (dipetakan via *rank-matching* ke distribusi probabilitas `EXP_020C`).
- **`H4_ZeroSum_InverseBeta_Teacher`:** Probabilitas mengikuti arah $\hat{\beta}_{\text{LB,ZeroSum}}$ hasil solver invers.
- **`H5_Band4_ConceptFlip_Teacher`:** Top-13% mengikuti Train, tetapi pita `13%–37%` mengalami *concept flip* (probabilitas ditekan di bawah prior, sementara bawah 63% naik ke prior).

**3 Keluaran Kunci Modul 3:**
1. **ABC-MC Posterior $P(H_k \mid \text{LB}_{1..14})$:** Proporsi simulasi per hipotesis yang mampu menghasilkan pola 14 skor LB aktual (`RMSE <= 0.015` sekaligus `LB_37% < 0.50` dan `LB_13% > 0.53`).
2. **False-Positive Audit Solver Invers:** Hitung $P(\hat{\beta}_{\text{solver, X10}} > 0 \mid H_k)$ — bila tinggi di bawah `H0_Random` atau `H5_Band4`, berarti klaim `X10 > 0` bisa merupakan artefak kolinearitas!
3. **MC Expected Information Gain (EIG) & *Power Analysis* untuk 7 Kandidat Probe:**
   - Untuk setiap kandidat probe $q \in \{\text{Q3\_X10}, \text{Q1\_X8==0}, \text{Q2\_X9}, \text{Q4\_X2}, \text{Q5\_X6}, \text{Q6\_X4}, \text{Q7\_X5}\}$, hitung distribusi skor Public LB di bawah setiap $H_k$ (dengan *90% Prediction Interval*) dan **Mutual Information**:
     $$\text{EIG}(q) = I\big(\text{LB}(q);\; H \mid \text{LB}_{1..14}\big) = H\big(\text{LB}(q)\big) - \sum_k P(H_k \mid \text{LB}_{1..14})\, H\big(\text{LB}(q) \mid H_k\big)$$
   - Probe dengan **EIG tertinggi** secara matematis adalah **1 kuota terbaik berikutnya** untuk dikirim ke Kaggle!

### Modul 4 — *Posterior-Weighted Monte Carlo 2-Slot Portfolio Optimizer* (`EXP_022D`)
- Memperbaiki kelemahan simulasi Monte Carlo lama (`EXP_020C` yang hanya menyimulasikan `H1_Train_Probabilistic`):
  - Mengevaluasi pasangan kandidat 2-slot final `(Slot 1, Slot 2)` terhadap **$R = 5.000$ skenario Private LB 70%** yang dibobot oleh **ABC-MC Posterior $P(H_k \mid \text{LB}_{\text{obs}})$**:
    $$U(\text{Slot}_1, \text{Slot}_2) = \mathbb{E}_{H \sim \text{Post}}\!\Big[\max\big(\text{BA}_{\text{Priv}}(\text{Slot}_1),\; \text{BA}_{\text{Priv}}(\text{Slot}_2)\big)\Big], \qquad \text{VaR}_{5\%}(\max)$$
- Diperbarui otomatis setiap kali 1 probe baru masuk dari Kaggle!

---

## 4. 8 Gerbang Evaluasi Otomatis (`R1`–`R8`)

| Gate | Nama Gerbang | Kriteria Lulus / Tindakan |
| :---: | :--- | :--- |
| **`R1`** | *Jackknife Stability Check* | Melaporkan `JK_SE`, `SignStable_Del1_%`, `SignStable_Del2_%`, dan leverage maksimum per submission. |
| **`R2`** | *Wild Bootstrap CI Audit* | Menghasilkan *95% CI* untuk seluruh 12 $\beta_{\text{LB}}$ tanpa matriks singular. |
| **`R3`** | *ABC-MC False-Positive Guard* | Melaporkan $P(\hat{\beta}_{\text{X10}} > 0 \mid H_0, H_1, H_5)$; bila *false positive* $> 25\%$, **turunkan prioritas asumsi X10-flip** dan utamakan probe ber-EIG tertinggi! |
| **`R4`** | *MC Probe EIG Ranking* | Memeringkat 7 kandidat probe berdasarkan **EIG (bit)** & **90% PI separation** — memilih Probe #1 secara objektif. |
| **`R5`** | *Epistemic Uncertainty Audit* | Mengkuantifikasi $\hat{\sigma}_{\text{epistemic}}$ per pita ranking (`0–13%`, `13–37%`, `37–100%`). |
| **`R6`** | *Posterior-Weighted 2-Slot Portfolio* | Membandingkan utilitas $\mathbb{E}[\max(\text{BA}_1, \text{BA}_2)]$ & $\text{VaR}_{5\%}$ dari semua kombinasi 2-slot historis. |
| **`R7`** | *100% Parquet, Zero CSV* | Seluruh 6 output ditulis sebagai `.parquet` di `modeling_script/output/`; `0` berkas `.csv`. |
| **`R8`** | *Zero-Autonomous Submission* | Eksekusi `EXP_022` memakai **`0` kuota Kaggle**; submission probe hanya dilakukan setelah persetujuan eksplisit Anda atas proposal hasil `R4`. |

---

## 5. Artefak Keluaran yang Akan Dihasilkan (100% Parquet)
1. `python_pipeline/exp022_resampling_mc_boot_jk.py` (skrip terintegrasi NumPy murni, `< 60s` lokal)
2. `modeling_script/output/exp_022a_jackknife_stability.parquet`
3. `modeling_script/output/exp_022b_bootstrap_ci_and_epistemic.parquet`
4. `modeling_script/output/exp_022c_abc_mc_hypotheses.parquet`
5. `modeling_script/output/exp_022c_probe_eig_ranking.parquet`
6. `modeling_script/output/exp_022d_mc_2slot_portfolio.parquet`
7. `modeling_script/output/exp_022_gates_summary.parquet`
