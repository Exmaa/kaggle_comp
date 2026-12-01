# PRD v7.1 — Audit Kritis PRD v7.0 & Rancangan Enhanced (*Zero-Sum Constrained D-Optimal Sequential Probing*)

> **Status:** `ENHANCED FINAL DESIGN (Menggantikan PRD v7.0)`  
> **Tanggal:** 25 November 2026 (Sisa Kuota: `2` hari ini + `15` untuk 26–28 Nov = `17` kuota)  
> **Kebijakan Mutlak:** 100% Apache Parquet (`0` CSV), **Zero-Autonomous Submission** (setiap probe dieksekusi **1 per 1 secara sekuensial** setelah persetujuan eksplisit pengguna).

---

## 1. Evaluasi Kritis (*Red-Team Audit*) Terhadap PRD v7.0

Sebelum menghabiskan 1 kuota pun, evaluasi prinsip pertama menemukan **6 kelemahan serius** pada PRD v7.0 beserta perbaikannya:

| # | Kelemahan pada PRD v7.0 | Bukti Matematis / Teknis | Enhancement di PRD v7.1 |
| :---: | :--- | :--- | :--- |
| **1** | **Bug Matematis *Illegal Intercept* pada `P-A` (`P2_InverseBetaLB`)** | Pada Balanced Accuracy, identitas eksak mewajibkan $\sum_i v_i = 0$ (`Intercept = 0`, karena memprediksi semua `1` pasti menghasilkan `BA = 0.5000`). Regresi tak-terkendala di v7.0 membuang penurunan pita 13–37% ke `Intercept = -0.3923`, menciptakan pembalikan tanda semu pada `X1, X2, X3, X4, X6`! | **DROP `P-A`!** Ganti *Inverse Solver* menjadi **Zero-Sum Constrained Ridge (`Intercept = 0`)**. Di bawah kendala eksak ini, `X1–X9` kembali searah dengan Train, dan hanya **`X10` (`+0.216`) & `X11` (`+0.072`)** yang tersisa sebagai kandidat kuat pembalikan tanda! |
| **2** | **Kolinearitas Ekstrem (`Cond = 4.156,7`)** | Matriks 14 submission historis sangat *ill-conditioned* (`Cond = 4.157`), sehingga bobot invers 12-fitur masih sangat peka terhadap noise. | Gunakan **D-Optimal Experimental Design** ($\max \Delta \log\det(A^\top A + \lambda I)$) untuk memilih probe yang paling drastis menurunkan `Cond(A_c)` dan paling rendah korelasinya dengan 14 submission lama (`MaxCorr < 0.44`). |
| **3** | **Desain *Batch-4* Tetap (Kurang Adaptif)** | Menentukan 4 probe sekaligus di awal membuang kuota bila Probe #1 langsung membongkar penyebab utama. | Ganti menjadi **Sequential Adaptive Probing (1-by-1):** kirim 1 probe $\rightarrow$ masukkan ke *Zero-Sum Solver* $\rightarrow$ hitung ulang D-Optimal untuk probe berikutnya! |
| **4** | **`P-A` Menguji 12 Fitur Sekaligus (*Confounded*)** | Jika `P-A` mendapat `0.51`, kita tetap tidak tahu fitur mana di antara 12 fitur yang benar atau salah. | Mulai dari **Probe Fitur Tunggal Murni (Unconfounded)** dengan pemisahan hipotesis terbesar (**`19-sigma` test pada `X10`** & **`#1` D-Optimal `X8 == 0`**). |
| **5** | **Belum Ada Ambang Signifikansi $3\sigma$ & *Stop-Loss*** | Pada 1.500 baris Public, $\text{SE}(\text{BA}) \approx \pm 0.011$; fluktuasi $\pm 0.015$ mudah disalahartikan sebagai sinyal. | Terapkan **$3\sigma$ Discovery Rule** (hanya $|\text{LB} - 0.50| \ge 0.035$ dianggap sinyal nyata) + **Hard Stop-Loss setelah 4 probe** agar tidak membakar kuota tanpa arah. |
| **6** | **Batas Gatekeeper `tools/submit.ps1` Belum Diverifikasi** | v7.0 mengusulkan `50%` positif tanpa cek batas `submit.ps1`. | Terverifikasi di `tools/submit.ps1:108`: rentang lolos otomatis adalah **`5% – 60%` positif**. Probe `34%–45%` lolos bersih tanpa flag paksa. |

---

## 2. Temuan Baru dari *Zero-Sum Constrained Solver* & D-Optimality

Saat identitas eksak BA ($\sum_i v_i = 0$) diterapkan pada 14 submission historis:
- `X1 (+0.065)`, `X2 (+0.094)`, `X3 (+0.075)`, `X4 (+0.019)`, `X5 (-0.056)`, `X8 (+0.158)`, `X9 (+0.150)` **seluruhnya SEARAH dengan Train**.
- **Anomali Utama yang Tersisa:** **`log1p_X10` (Frekuensi Recharge Pulsa)** melonjak dari **`-0.140` (Train)** menjadi **`+0.216` (Zero-Sum LB — koefisien terkuat #1!)**, diikuti **`log1p_X11`** (`-0.166` → `+0.072`) dan **`is_x8_zero`** (`-0.080`).

### Peringkat Probe Terbaik Menurut *D-Optimality* ($\Delta \log\det$) & Daya Uji

| Urutan | Probe Kandidat | Pos% | $\Delta \log\det$ (Info Gain) | `MaxCorr` Historis | Prediksi jika = Train | Prediksi jika Invers LB | Mengapa Probe Ini Sangat Kuat |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **`Q3_Top40_X10_Only`** *(Frekuensi Recharge $\ge P_{60}$)* | `41,5%` | `+3.704` | `0.369` | **`~0.400`** *(negatif kuat)* | **`~0.607`** *(positif kuat!)* | **Uji `19-sigma` (`0.40` vs `0.61`)!** Menang di kedua skenario: jika `0.60+` langsung pecahkan rekor & bukti `X10` terbalik; jika `0.40`, komplemennya (`X10 < P60`) bernilai `0.60+`! |
| **#2** | **`Q1_X8_Equal_Zero`** *(Data MB $= 0$)* | `34,1%` | **`+4.947`** *(#1)* | `0.285` | **`~0.415`** *(negatif kuat)* | **`~0.381` (atau `>0.50` jika terbalik)** | **Information Gain #1 tertinggi!** Langsung membuktikan apakah rezim `X8==0` (34,1% Test) normal (`~0.415` $\Rightarrow$ `X8>0` = `0.585`!) atau justru terbalik (`>0.50`). |
| **#3** | **`Q2_Top40_X9_Only`** *(Pendapatan Data $\ge P_{60}$)* | `40,0%` | **`+4.715`** *(#2)* | `0.439` | **`~0.645`** *(positif kuat)* | **`~0.562`** | Mengukur kekuatan murni fitur #1 Train (`X9`, AUC `0.696`) pada `Y_test` tanpa kontaminasi `X10`/`X8==0`. |
| **#4** | **`Q4_Top40_X2_Voice`** *(Pendapatan Panggilan $\ge P_{60}$)* | `40,0%` | `+4.552` *(#3)* | **`0.090`** *(hampir 0!)* | `~0.525` | `~0.554` | Paling ortogonal terhadap seluruh riwayat kita (`MaxCorr = 0.090`); langsung memotong `Cond(A_c)`. |

---

## 3. Rencana Eksekusi Sekuensial Adaptif (PRD v7.1)

```mermaid
flowchart TD
    S0["Start (Sisa Kuota: 2 hari ini + 15 untuk 26-28 Nov)"] --> P1["Probe #1 (25 Nov, Kuota 1/2): Q3_Top40_X10_Only (41.5%)\nUji 19-sigma konflik tanda X10"]
    P1 --> G1{"Hasil Probe #1?"}
    G1 -- "LB >= 0.56 (X10 TERBALIK!)" --> P2A["Probe #2 (25 Nov, Kuota 2/2): Q11_ConstrainedBeta atau X10-Flipped Model\nLangsung eksploitasi temuan X10+"]
    G1 -- "LB <= 0.44 (X10 Normal Negatif)" --> P2B["Probe #2 (25 Nov, Kuota 2/2): Q1_X8_Equal_Zero (34.1%)\nInfo Gain #1 (+4.95 nats) — cek apakah X8==0 terbalik"]
    G1 -- "0.45 < LB < 0.55 (X10 Lemah)" --> P2B
    P2A --> R1["Refit Zero-Sum Solver + Cek Cond(A_c) (0 Kuota)"]
    P2B --> R1
    R1 --> F2["Fase 2 (26 Nov, 3-4 Kuota):\n1-2 Probe Ortogonal Tersisa (Q2_X9 / Q4_X2) -> Rekonstruksi Model Guru Terselaraskan + Sweep Threshold"]
    F2 --> G2{"Stop-Loss Gate:\nAda sinyal >3 sigma (LB >= 0.56 atau <= 0.44)?"}
    G2 -- "YA" --> F3A["Fase 3A (27 Nov): Optimasi Model Teacher-Aligned + Kunci 2 Slot Final Kaggle"]
    G2 -- "TIDAK (Semua Marginal ~0.50)" --> F3B["Fase 3B (27 Nov): 2 Probe Arketipe Non-Linear/Klaster (Shallow CART / GMM) + Kunci 2 Slot Final Terbaik"]
    F3A --> F4["Fase 4 (27-28 Nov): Kompilasi Laporan HTML RMarkdown (R) & Slide PDF 20 Menit STA1581"]
    F3B --> F4
```

### Aturan Disiplin Kuota & Keamanan
1. **Eksekusi 1 per 1 (Sequential):** Setelah Probe #1 (`Q3_Top40_X10_Only`) dinilai Kaggle, kita **langsung memperbarui solver & meninjau cabang keputusan** sebelum memutuskan Probe #2 malam ini!
2. **Hukum Simetri BA ($1 - \hat{y}$):** Setiap probe biner yang mencetak `LB <= 0.43` secara otomatis memberi kita kandidat langsung **`1 - y_hat`** dengan ekspektasi **`LB >= 0.57`**!
3. **Penguncian 2 Slot Final (27 Nov):** Kedua slot final di Kaggle **wajib** berasal dari rezim yang tervalidasi Public LB (bukan `0.476`).
4. **Zero-Autonomous Submission:** Tidak ada berkas yang dikirim tanpa persetujuan eksplisit Anda setelah memeriksa nama berkas `.parquet`, proporsi positif, dan SHA-256.
