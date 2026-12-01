# PRD FINAL 03 — Kerangka Evaluasi & Quality Gate untuk Tiap Dokumen Keperluan (`KAGGLE_AUTO_WIN`)

| Atribut | Nilai |
| :--- | :--- |
| **Kode Dokumen** | `PRD-FINAL-03` (Evaluasi) |
| **Proyek / Tim** | Praktikum Sains Data (`STA1581`) — Tim **pecutAI** (Juara #1 Private LB: `0.89882`) |
| **Tanggal Penyusunan** | 30 November 2026 |
| **Acuan Desain** | [`PRD_FINAL_01_GOALS_DAN_DESAIN_KEPERLUAN.md`](PRD_FINAL_01_GOALS_DAN_DESAIN_KEPERLUAN.md) |
| **Acuan Eksekusi** | [`PRD_FINAL_02_EKSEKUSI_KEPERLUAN.md`](PRD_FINAL_02_EKSEKUSI_KEPERLUAN.md) |

---

## 1. Prinsip Evaluasi (*Fail Faster, Fail Better*)

Setiap dokumen keperluan wajib lolos **Quality Gate objektif (PASS/FAIL)** sebelum pengumpulan **H-1**. Jika satu *gate* kritis bernilai **FAIL**, dokumen dikembalikan ke fase eksekusi (`PRD-FINAL-02`) hingga 100% **PASS**.

```mermaid
flowchart LR
    G1["Gate A: Laporan HTML"] --> GO{"Semua Gate PASS?"}
    G2["Gate B: Slide PDF 15m"] --> GO
    G3["Gate C: Q&A 5m"] --> GO
    G4["Gate D: Peer-Review 4x"] --> GO
    G5["Gate E: Kepatuhan H-1"] --> GO
    GO -- Ya --> OK["GO: Siap Kumpul H-1 & Presentasi Rabu"]
    GO -- Tidak --> FIX["NO-GO: Diagnosa & Perbaiki via PRD-FINAL-02"]
```

---

## 2. Quality Gate per Dokumen Keperluan

### 2.1 Gate Doc-A — Evaluasi Laporan Sintaks Program (`.html`)

| ID Gate | Kriteria Evaluasi Wajib | Cara Uji / Bukti | Status Target |
| :--- | :--- | :--- | :---: |
| **QA-A1** | **Paritas Plot 100%:** Seluruh grafik di slide (`fig1`–`fig4`) tampil jelas di `.html`. | Buka `.html` di browser *offline* & cek matriks Bagian 3. | `PASS` |
| **QA-A2** | **Narasi Penjelasan Sintaks:** Setiap blok kode R memiliki penjelasan tujuan, parameter, dan interpretasi output. | Audit manual tiap *code chunk* pada `.Rmd`. | `PASS` |
| **QA-A3** | **Kronologi Pemodelan:** Urutan bab mengikuti EDA → Preprocessing/CV → FE → Modeling/OVB → Evaluasi → Bisnis. | Periksa daftar isi (*TOC*) pada `.html`. | `PASS` |
| **QA-A4** | **Reproduksi 100% R & Parquet:** Render `.Rmd` berjalan tanpa *error*, tanpa membaca/menulis `.csv`. | Jalankan `rmarkdown::render(...)` dari sesi R bersih. | `PASS` |
| **QA-A5** | **Self-Contained:** File `.html` dapat dibuka utuh saat dipindahkan ke folder/laptop lain tanpa internet. | Pindahkan salinan `.html` ke folder lain & buka di browser. | `PASS` |

---

### 2.2 Gate Doc-B — Evaluasi Slide Presentasi 15 Menit (`.pdf`)

| ID Gate | Kriteria Evaluasi Wajib | Cara Uji / Bukti | Status Target |
| :--- | :--- | :--- | :---: |
| **QA-B1** | **Kepatuhan Waktu (Anti-Overtime):** Total durasi gladi resik **<= 14 menit 30 detik** (cadangan 30 detik dari batas 15 menit). | Catat *stopwatch* pada 2× gladi resik penuh. | `PASS` |
| **QA-B2** | **Partisipasi 4 Anggota:** Seluruh 4 anggota mendapat jatah berbicara seimbang (`3,5–4,0 menit` per orang). | Periksa label pembicara pada Slide 1–12 & log gladi resik. | `PASS` |
| **QA-B3** | **Kebersihan Visual PDF:** Tidak ada teks terpotong, tumpang tindih, halaman kosong liar, atau grafik buram. | Inspeksi halaman 1 s.d. 14 PDF pada layar 100% & *fullscreen*. | `PASS` |
| **QA-B4** | **Konsistensi Angka:** Seluruh skor LB (`0.89882`, `0.89928`, `-0.00046`, `0.89969`, `PSI 0.0027`) identik dengan `Doc-A`. | Cek silang baris-per-baris dengan Matriks Bagian 3. | `PASS` |

---

### 2.3 Gate Doc-C — Evaluasi Playbook Sesi Tanya Jawab 5 Menit

| ID Gate | Kriteria Evaluasi Wajib | Cara Uji / Bukti | Status Target |
| :--- | :--- | :--- | :---: |
| **QA-C1** | **Kesiapan Defensif vs Beta:** Minimal 10 pertanyaan kritis terjawab ringkas (**<= 45 detik/jawaban**) dengan bukti numerik. | Uji *mock Q&A* 5 menit oleh anggota tim. | `PASS` |
| **QA-C2** | **Kesiapan Penanya (AlphaAnalytics & Terminator):** Tersedia minimal 2 pertanyaan utama + 1 cadangan untuk masing-masing kelompok. | Verifikasi draf pertanyaan di `Doc-C` (spesifik, sopan, objektif). | `PASS` |
| **QA-C3** | **Distribusi Penjawab:** Setiap anggota memahami segmen pertanyaan yang menjadi tanggung jawabnya. | Konfirmasi pembagian penjawab saat gladi resik. | `PASS` |

---

### 2.4 Gate Doc-D — Evaluasi Peer-Review Google Form (4×)

| ID Gate | Kriteria Evaluasi Wajib | Cara Uji / Bukti | Status Target |
| :--- | :--- | :--- | :---: |
| **QA-D1** | **Kesiapan Akses Form:** Tautan `https://forms.gle/DrWbepvi9H6rZLFT6` dapat dibuka pada perangkat PIC (Anggota 4). | Uji buka tautan form H-1 (tanpa men-submit). | `PASS` |
| **QA-D2** | **Kelengkapan 4 Target (Hari Rabu):** Form disubmit tepat **4 kali** untuk `Terminator`, `DataAlchemists`, `Beta`, `AlphaAnalytics` (tidak menilai `PecutAI`). | Simpan 4 *screenshot* bukti konfirmasi submit. | `PASS` |
| **QA-D3** | **Kualitas Penilaian:** Nilai objektif mencakup 5 aspek + *feedback* konstruktif (1 apresiasi + 1 saran konkret). | Audit cepat oleh Anggota 1 sebelum klik *Submit*. | `PASS` |

---

### 2.5 Gate Doc-E — Evaluasi Kepatuhan Kaggle & Pengumpulan H-1

| ID Gate | Kriteria Evaluasi Wajib | Cara Uji / Bukti | Status Target |
| :--- | :--- | :--- | :---: |
| **QA-E1** | **Zero-CSV & Zero-Leakage:** Tidak ada file `.csv` tabular atau kebocoran `.env`/`kaggle.json` di repositori & laporan. | Jalankan `tools/audit_submissions.ps1` → semua `PASS`. | `PASS` |
| **QA-E2** | **Kaggle Notebook Private:** Seluruh notebook kompetisi pada akun Kaggle tim berstatus **Private**. | Verifikasi langsung di tab *Code* Kaggle. | `PASS` |
| **QA-E3** | **Ketepatan Pengumpulan H-1:** File `.html` & `.pdf` final terkumpul sebelum batas H-1 + *backup* tersedia di 2 laptop & USB. | Simpan bukti unggah portal & catat SHA-256 di `Doc-E`. | `PASS` |

---

## 3. Matriks Paritas 1-to-1 (Slide PDF vs Laporan HTML)

Setiap elemen visual dan metrik yang tampil pada `Doc-B` wajib diverifikasi keberadaannya pada `Doc-A`:

| Elemen / Metrik | Nilai Terverifikasi | Lokasi di Slide (`Doc-B`) | Lokasi di Laporan (`Doc-A`) | Paritas |
| :--- | :--- | :--- | :--- | :---: |
| Final Private LB 5 Tim | `#1 pecutAI 0.89882` s.d. `#5 0.69260` | Slide 2 & Appendix A2 | Bab 1 & Bab 5 | `[ ]` |
| Margin & *Shake-Up* | `+0.02252` vs `#2`; `-0.00046` | Slide 2 & Slide 7 | Bab 1 & Bab 5 | `[ ]` |
| Validasi *Late* `EXP_034` | `0.89969` (`+0.00165`) | Slide 2 & Slide 11 | Bab 5 | `[ ]` |
| `fig1_lb_trajectory_public_vs_private.png` | Trajektori Public vs Private LB | Slide 7 | Bab 5 | `[ ]` |
| `fig2_eda_inverted_u_and_sign_flip.png` | *Inverted-U* (`X5, X7`) & *Sign-Flip* (`X10, X11`) | Slide 5 | Bab 2 | `[ ]` |
| `fig3_ovb_elimination_proof.png` | Bukti eliminasi OVB (`-0.1844` → `+0.1420`) | Slide 6 | Bab 3 | `[ ]` |
| `fig4_drift_psi_ks_and_threshold_parabola.png` | `PSI = 0.0027`, `KS = 0.0144`, `q = 42%` | Slide 9 | Bab 5 | `[ ]` |
| Exact Match Juara #1 | `100%` cocok `submission_exp033_wave1_champion.parquet` | Slide 8 | Bab 4 | `[ ]` |

---

## 4. Rubrik Self-Audit 7 Kriteria Penilaian Dosen

Gunakan rubrik berikut pada **H-1 Sore** (target total skor internal **>= 95 / 100**):

| No | Kriteria Penilaian Resmi | Bobot Acuan | Indikator Nilai Sempurna (Skor 100) | Skor Internal |
| :---: | :--- | :---: | :--- | :---: |
| 1 | **Ranking di Kaggle** | 20% | Peringkat **#1 Private LB (`0.89882`)**, unggul jauh `+0.02252` dari `#2`. | `100` *(Terkunci)* |
| 2 | **Tahapan Pemodelan (Laporan & Slide)** | 15% | Runtut dari EDA → Leakage → FE → OVB → Ensemble → Audit PSI/KS, 100% sinkron. | `[ ]` |
| 3 | **Kreativitas & Feature Engineering** | 15% | Pemisahan blok bebas OVB, fitur *Inverted-U*, interaksi `MM8/MM9`, 5 famili lintas-paradigma. | `[ ]` |
| 4 | **Interpretasi Hasil & Insight Bisnis** | 15% | Terjemahan profil pelanggan `Y = 1` ke rekomendasi kampanye akuisisi kanal bank. | `[ ]` |
| 5 | **Kualitas Visualisasi** | 10% | 4 grafik tajam, label sumbu jelas, konsisten antara Slide PDF dan Laporan HTML. | `[ ]` |
| 6 | **Kualitas & Cara Presentasi** | 15% | 4 anggota berbicara lancar, transisi mulus, selesai **<= 14:30** (anti-*overtime*). | `[ ]` |
| 7 | **Kemampuan Menjawab Pertanyaan** | 10% | Jawaban berbasis bukti angka <= 45 detik menghadapi **Beta**, didukung Slide Appendix. | `[ ]` |

---

## 5. Keputusan Go / No-Go & Pencatatan Hasil Hari Rabu

- **Kriteria GO (H-1):** Seluruh *gate* `QA-A1..A5`, `QA-B1..B4`, `QA-C1..C3`, `QA-D1`, dan `QA-E1..E3` berstatus **PASS** serta 100% baris pada Matriks Paritas (Bagian 3) tercentang.
- **Kriteria Selesai Penuh (Hari Rabu):**
  - `[ ]` Presentasi selesai <= 15 menit tanpa *overtime*.
  - `[ ]` Sesi tanya jawab 5 menit bersama **Beta** selesai lancar.
  - `[ ]` Pertanyaan resmi telah disampaikan kepada **AlphaAnalytics** dan **Terminator**.
  - `[ ]` Google Form Peer-Review (`https://forms.gle/DrWbepvi9H6rZLFT6`) telah disubmit **4 kali** (4 bukti *screenshot* tersimpan).
