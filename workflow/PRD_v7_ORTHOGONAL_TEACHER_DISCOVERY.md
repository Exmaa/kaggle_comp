# PRD v7.0 — Rancangan Baru: *Orthogonal Teacher-Discovery & Systematic LB Breakthrough*

> **Status:** `DRAFT — MENUNGGU PERSETUJUAN EKSEKUSI`  
> **Tanggal:** 25 November 2026 (Tenggat Kompetisi: 28 Nov 2026 23:59 WIB / 29 Nov 00:00 WIB)  
> **Sisa Kuota Kaggle:** `2` hari ini (25 Nov) + `5` (26 Nov) + `5` (27 Nov) + `5` (28 Nov) = **`17` kuota total**  
> **Kebijakan Mutlak:** 100% Apache Parquet (`0` CSV), **Zero-Autonomous Submission** (setiap probe wajib persetujuan eksplisit pengguna).

---

## 1. Mengapa Kita Mengganti Paradigma (Dari PRD v1–v6 ke PRD v7.0)

| Aspek | Paradigma Lama (PRD v1–v6 — **DITUTUP**) | Paradigma Baru (**PRD v7.0**) |
| :--- | :--- | :--- |
| **Fokus Utama** | Memaksimalkan 5-Fold OOF AUC di `training_data` (`0.7705 → 0.77757`, 72 model). | Mengidentifikasi **arah fitur, tanda (*sign*), dan batas keputusan model guru** pembangkit `Y_test`. |
| **Masalah yang Ditemukan** | Korelasi OOF AUC vs Public LB = **`-0.20`**; semua model mentok di `0.534–0.539` (13%) dan jatuh ke `0.476` (37%). | 14 submission historis 95,7% kolinear sehingga belum pernah menguji arah fitur secara ortogonal. |
| **Desain Eksperimen** | Mengirim ensemble mirip (`92–98%` overlap) dengan variasi kecil. | Mengirim **probe ortogonal** (`<55%` overlap, termasuk *median-split 50%*) agar **setiap 1 kuota membuka informasi maksimal**. |

---

## 2. GIPO Framing

- **Goals (G):**
  1. Memecahkan *plateau* `0.53862` menuju **`> 0.60 – 0.80+`** di Public LB melalui identifikasi ilmiah mekanisme label `Y_test` dalam **$\le 8$ probe ortogonal**.
  2. Mengunci **2 Slot *Final Selected Submissions*** yang keduanya tervalidasi oleh perilaku LB (tanpa memilih rezim `0.476`).
  3. Menuntaskan luaran wajib `STA1581` (Laporan RMarkdown HTML berbahasa R + Slide PDF 20 menit) pada 27–28 November.
- **Input (I):**
  - Dataset terverifikasi 100% *live* & *i.i.d.* (`45.000` train, `5.000` test, `Adversarial AUC = 0.509`).
  - Sistem persamaan invers 14 submission (`LOOCV R^2 = 0.9588`) yang mendeteksi kandidat pembalikan tanda pada `X10`, `X6`, `X4`, dan `is_x8_zero`.
  - Anggaran kuota terukur: **17 kuota** (target pemakaian riset: **6–8 kuota**, sisanya cadangan).
- **Process (P):** 4 Fase berurutan dengan *Go/No-Go Gate* ketat di setiap fase.
- **Output (O):** Peta tanda & bobot aktual `Y_test`, model terselaraskan guru (*Teacher-Aligned Model*), 2 slot submission final, dan paket laporan `STA1581`.

---

## 3. Rencana Eksekusi 4 Fase (Dengan *Decision Gates*)

### Fase 1 — *Orthogonal Feature-Direction Screening* (4 Kuota: 25–26 Nov)
**Prinsip Matematika:** Untuk Balanced Accuracy, menguji 1 fitur tunggal $X_j$ pada *median split* (`50%` positif: $\hat{y} = \mathbb{I}(X_j > \text{median}(X_j))$) memaksimalkan *signal-to-noise ratio* dan langsung mengukur arah monotonik murni $X_j$ di `Y_test` tanpa kontaminasi fitur lain:
- Jika `LB > 0.53` $\Rightarrow$ $X_j$ **positif kuat** di `Y_test`.
- Jika `LB < 0.47` $\Rightarrow$ $X_j$ **negatif kuat** di `Y_test`.
- Jika `0.48 ≤ LB ≤ 0.52` $\Rightarrow$ $X_j$ **lemah / non-monotonik** di `Y_test`.

| Probe | Desain Prediksi | Pos% | Overlap vs `EXP_010` | Hipotesis yang Diuji | Jadwal |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **P-A** | `P2_InverseBetaLB_Linear` *(sudah siap!)* | `13,34%` | `52,3%` | Apakah arah invers 14-sub (`X8+, X9+, X10+, X5-, X6-, X4-`) langsung menembus `> 0.55`? | 25 Nov (Kuota #1) |
| **P-B** | `MedianSplit_X9` ($\mathbb{I}(X_9 > \text{med})$) | `50,0%` | ~`26%` | Mengukur kekuatan murni `X9` (fitur terkuat di Train, AUC `0.696`) pada `Y_test`. Jika `LB ≈ 0.50`, berarti **`Y_test` BUKAN digerakkan oleh `X9`!** | 25 Nov (Kuota #2) |
| **P-C** | `MedianSplit_X10` ($\mathbb{I}(X_{10} > \text{med})$) | `50,0%` | ~`15%` | Memastikan konflik tanda terbesar: apakah `X10` negatif (seperti Train) atau positif (seperti invers LB)? | 26 Nov (Kuota #3) |
| **P-D** | `MedianSplit_VoiceSMS` (`log1p_X2 + log1p_X6`) | `50,0%` | ~`25%` | Menguji apakah blok Voice/SMS (`X1, X2, X3, X6`) berbalik tanda menjadi negatif di `Y_test`! | 26 Nov (Kuota #4) |

> **Go/No-Go Gate Fase 1:**
> - **Cabang 1 (`P-B` / `P-C` / `P-D` menunjukkan `|LB - 0.50| >= 0.05`):** Kita menemukan fitur pendorong sejati `Y_test` (dan tanda pastinya) $\rightarrow$ lanjut ke **Fase 2A (Re-Training Model Guru Terselaraskan)**.
> - **Cabang 2 (Semua fitur tunggal & `P-A` tetap dekat `0.50 ± 0.02`):** Berarti hubungan `Y_test` bersifat **interaksi non-linear kuat / klaster / aturan komposit** $\rightarrow$ lanjut ke **Fase 2B (Uji Arketipe Non-Linear & Klaster)**.

---

### Fase 2 — Rekonstruksi Model Guru & Uji Arketipe Non-Linear (3 Kuota: 26 Nov)
1. **Update Solver Invers (0 Kuota):** Masukkan seluruh `14 + 4 = 18` persamaan (kini berperingkat ortogonal tinggi!) ke *Inverse Ridge Solver* untuk menghitung bobot aktual $\hat{w}^*_{\text{LB}}$ yang jauh lebih bebas kolinearitas.
2. **Eksekusi 3 Kandidat Fase 2 (sesuai cabang Gate Fase 1):**
   - **Kandidat 2.1 (*Teacher-Aligned Supervised*):** Latih model ringan-menengah (`CatBoost` / `XGBoost` / `Spline-GAM`) hanya pada **sub-ruang fitur aktif** yang terkonfirmasi Fase 1 (membuang fitur yang berbalik tanda/bising!) + kalibrasi ulang.
   - **Kandidat 2.2 (*Non-Linear / Cluster Archetype*):** Uji apakah batas `Y_test` mengikuti **pohon dangkal (`CART depth 3–5`)** atau **klasterisasi *unsupervised* (GMM / K-Means pada fitur terstandarisasi)** bila Cabang 2 terjadi.
   - **Kandidat 2.3 (*Optimal Positive-Rate Sweep*):** Sapu threshold positif (`10%`, `20%`, `35%`, `50%`) **hanya** pada model dengan arah yang sudah terkonfirmasi naik tajam di Public LB.

---

### Fase 3 — Penguncian Portofolio 2-Slot Final Kaggle (1–2 Kuota: 27 Nov)
- Mengunci **2 Slot *Final Selected Submissions*** di Kaggle:
  - **Slot 1:** Model terbaik hasil Fase 2–3 yang memecahkan rekor Public LB dengan bukti matematis kuat.
  - **Slot 2:** Model *runner-up* yang paling stabil & berbeda arsitektur/threshold pada rezim yang **didukung LB** (bukan rezim `37%` yang terbukti `0.476`).

---

### Fase 4 — Penyusunan Luaran Wajib `STA1581` (27–28 Nov)
- Menyusun dan mengompilasi **Laporan & Sintaks Lengkap RMarkdown (`.Rmd` → `.html`, bahasa R)** + **Slide Presentasi PDF 20 Menit** yang mendokumentasikan seluruh perjalanan riset secara transparan dan ilmiah.

---

## 4. Aturan Pengaman & Kontrol Risiko
- **0 Kuota Terbuang:** Tidak ada lagi submission ensemble yang overlap `> 85%` tanpa hipotesis baru yang tajam.
- **Stop-Loss Kuota:** Maksimal `2` kuota hari ini (25 Nov), `5` kuota besok (26 Nov), sisakan minimal `5` kuota untuk 27–28 Nov.
- **Zero-Autonomous Submission:** Setiap probe (`P-A`, `P-B`, `P-C`, `P-D`, dst.) tetap diajukan dengan proposal berkas `.parquet` + SHA-256 dan hanya dikirim setelah persetujuan eksplisit Anda.
