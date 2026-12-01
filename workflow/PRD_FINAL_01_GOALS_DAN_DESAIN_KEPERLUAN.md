# PRD FINAL 01 — Goals & Desain untuk Tiap Dokumen Keperluan (`KAGGLE_AUTO_WIN`)

| Atribut | Nilai |
| :--- | :--- |
| **Kode Dokumen** | `PRD-FINAL-01` (Goals & Desain) |
| **Proyek / Tim** | Praktikum Sains Data (`STA1581`) — Tim **pecutAI** (Juara #1 Private LB: `0.89882`) |
| **Tanggal Penyusunan** | 30 November 2026 |
| **Target Pengumpulan** | **H-1** sebelum presentasi hari Rabu |
| **Dokumen Pendamping** | [`PRD_FINAL_02_EKSEKUSI_KEPERLUAN.md`](PRD_FINAL_02_EKSEKUSI_KEPERLUAN.md) & [`PRD_FINAL_03_EVALUASI_KEPERLUAN.md`](PRD_FINAL_03_EVALUASI_KEPERLUAN.md) |

---

## 1. Kerangka GIPO & Temuan Audit Kesenjangan Eksisting

- **Goals (G):** Memenuhi 100% ketentuan akademik `STA1581`, ketentuan hasil Kaggle, dan teknis presentasi hari Rabu (**15 menit presentasi + 5 menit Q&A**) untuk meraih nilai maksimum pada seluruh **7 kriteria penilaian**.
- **Input (I):**
  - Hasil resmi Kaggle API (`data-science-competition-2026`): `#1 pecutAI (0.89882)`, `#2 Terminator-Paralel2 (0.87630)`, `#3 DataAlchemists (0.82790)`, `#4 Beta-Paralel2 (0.81703)`, `#5 AlphaAnalytics-Paralel2 (0.69260)`.
  - Panduan resmi tugas UAS ([`meta_data/Project Praktikum Sains Data.pptx`](../meta_data/Project%20Praktikum%20Sains%20Data.pptx)).
  - Ketentuan teknis presentasi hari Rabu & tautan Peer-Review Google Form (`https://forms.gle/DrWbepvi9H6rZLFT6`).
  - Artefak eksisting pada folder [`reports/`](../reports/).
- **Process (P):** Merancang spesifikasi arsitektur, konten, dan struktur untuk **5 dokumen keperluan** yang menutup seluruh kesenjangan audit.
- **Output (O):** Spesifikasi desain final siap eksekusi untuk 5 dokumen keperluan (Doc-A s.d. Doc-E).

### Audit Kesenjangan Artefak Eksisting (Wajib Ditutup)

| ID Gap | Temuan Audit Saat Ini | Risiko Nilai | Target Perbaikan |
| :--- | :--- | :--- | :--- |
| **GAP-01** | `STA1581_Presentasi_20Menit_pecutAI_Rank1.pdf` masih dirancang untuk **20 menit** (16 slide) tanpa pembagian 4 pembicara. | *Overtime* saat presentasi hari Rabu (batas ketat **15 menit**). | Rancang ulang menjadi dek **15 menit** (12–13 slide inti + 2 slide cadangan Q&A) dengan pembagian **4 pembicara** eksplisit. |
| **GAP-02** | `STA1581_Final_Report_pecutAI_Rank1.Rmd` belum menampilkan 4 plot utama (`fig1`–`fig4`) yang muncul di slide. | Melanggar aturan wajib PPTX: *semua plot & output di presentasi harus ada di file sintaks `.html`*. | Tanamkan kode pembangkit & rendering seluruh plot (`fig1`–`fig4`) dan tabel output ke dalam `.Rmd` → `.html`. |
| **GAP-03** | Belum ada Playbook Q&A 5 menit untuk menghadapi **Beta** serta bertanya ke **AlphaAnalytics** dan **Terminator**. | Kehilangan poin pada aspek *Kemampuan Menjawab Pertanyaan* & kualitas diskusi. | Susun **Doc-C: Playbook Q&A 5 Menit** (defensif & ofensif/penanya). |
| **GAP-04** | Belum ada lembar kerja rubrik Peer-Review Google Form 4× (`https://forms.gle/DrWbepvi9H6rZLFT6`). | Penilaian terburu-buru, subjektif, atau terlewat 1 dari 4 kelompok. | Susun **Doc-D: Panduan & Lembar Kerja Peer-Review 4×**. |

---

## 2. Peta 5 Dokumen Keperluan & Pemetaan ke 7 Kriteria Penilaian

```mermaid
flowchart LR
    K[Hasil Kaggle #1: 0.89882] --> E[Doc-E: Kepatuhan Kaggle & Paket H-1]
    A[Doc-A: Laporan Sintaks HTML] --> B[Doc-B: Slide Presentasi PDF 15m]
    B --> C[Doc-C: Playbook Q&A 5m]
    D[Doc-D: Rubrik Peer-Review 4x] --> H[Hari Rabu: 15m + 5m + 4x Form]
    E --> H
    C --> H
```

| Kode | Nama Dokumen Keperluan | Format & Lokasi Target | Kriteria Penilaian yang Didukung |
| :--- | :--- | :--- | :--- |
| **Doc-A** | Laporan Sintaks Program Lengkap RMarkdown | `reports/STA1581_Final_Report_pecutAI_Rank1.html` (dari `.Rmd`) | Tahapan pemodelan, Kreativitas FE, Interpretasi & *insight*, Kualitas visualisasi |
| **Doc-B** | Slide Presentasi Eksekutif 15 Menit (4 Pembicara) | `reports/STA1581_Presentasi_15Menit_pecutAI_Rank1.pdf` | Tahapan pemodelan, Interpretasi, Visualisasi, Kualitas/cara presentasi |
| **Doc-C** | Playbook Sesi Tanya Jawab 5 Menit (Defensif & Penanya) | `reports/STA1581_Playbook_QA_5Menit_pecutAI.md` | Kemampuan menjawab pertanyaan & peran penanya resmi |
| **Doc-D** | Panduan & Lembar Kerja Peer-Review Google Form (4×) | `reports/STA1581_Peer_Review_Rubric_4Kelompok.md` | Kepatuhan penilaian objektif & *feedback* konstruktif 4 kelompok |
| **Doc-E** | Paket Verifikasi Kaggle & Pengumpulan H-1 | `reports/STA1581_H1_Submission_Manifest.md` | Ranking Kaggle (#1), kepatuhan 100% R, Notebook *Private*, ketepatan waktu H-1 |

---

## 3. Spesifikasi Goals & Desain per Dokumen Keperluan

### 3.1 Doc-A — Laporan Sintaks Program Lengkap RMarkdown (`.Rmd` → `.html`)

- **Goals:** Menyediakan dokumentasi kode R *end-to-end* yang dapat direproduksi, mudah dibaca dosen, dan memiliki **paritas 100%** terhadap seluruh plot dan angka yang ditampilkan pada slide presentasi.
- **Aturan Wajib (Non-Negotiable):**
  1. Memuat **penjelasan narasi untuk setiap blok sintaks** (dilarang hanya menempelkan kode mentah).
  2. Mengikuti urutan tahapan pemodelan secara kronologis (EDA → Preprocessing & CV → Feature Engineering → Pemodelan & Eliminasi OVB → Evaluasi & Validasi Private LB).
  3. Menampilkan **seluruh plot (`fig1`–`fig4`) dan tabel output** yang muncul pada `Doc-B` (Slide PDF).
  4. Menggunakan 100% bahasa **R** dan pembacaan data eksklusif **Apache Parquet** (`nanoparquet::read_parquet()`).
- **Desain Struktur Bab (`STA1581_Final_Report_pecutAI_Rank1.Rmd`):**
  1. **Bab 1 — Identitas, Kerangka GIPO, & Ringkasan Hasil Kaggle:** Tabel perbandingan 5 tim Private LB + *margin* `+0.02252` + *zero shake-up* `-0.00046`.
  2. **Bab 2 — Pemuatan Data Parquet & Forensik EDA:** Deteksi jebakan `ID` (`1..36598` vs `36599..45000`), audit CSI/PSI `X1..X11`, dan **Plot `fig2` (Inverted-U `X5, X7` & Sign-Flip `X10, X11`)**.
  3. **Bab 3 — Preprocessing, Validasi Stratified CV, & Rekayasa Fitur Blok Terpisah:** Definisi 48 fitur Blok 1A, 18 fitur Blok 1B, rasio domain telekomunikasi, serta pembuktian matematis & **Plot `fig3` (Eliminasi Omitted-Variable Bias)**.
  4. **Bab 4 — Eksperimen Multi-Famili & Konstruksi Model Final `EXP_033`:** Dekomposisi aditif 5 famili (`CatBoost`, `LightGBM`, `XGBoost`, `GAM`, `Two-Tower NAM`), pembobotan `SCAD`, dan verifikasi `Exact Match 100%` terhadap file juara (`submission_exp033_wave1_champion.parquet`).
  5. **Bab 5 — Evaluasi Stabilitas, Thresholding, & Trajektori Leaderboard:** Audit `Score PSI = 0.0027`, `KS-Drift = 0.0144`, **Plot `fig4` (Drift PSI/KS & Parabola Threshold `q = 42%`)**, serta **Plot `fig1` (Trajektori Public vs Private LB & Validasi Late `EXP_034 = 0.89969`)**.
  6. **Bab 6 — Interpretasi Bisnis & Rekomendasi Aksi Kanal Perbankan:** Segmentasi pelanggan prioritas tinggi (`Y = 1`) untuk kampanye *recharge* ATM/mobile banking.
- **Desain Visual HTML:** `toc: true`, `toc_float: true`, `theme: flatly`, `code_folding: show`, `self_contained: true` (agar file `.html` tunggal dapat dibuka *offline* tanpa aset eksternal putus).

---

### 3.2 Doc-B — Slide Presentasi Eksekutif 15 Menit (`.pdf`)

- **Goals:** Menyampaikan cerita ilmiah, keunggulan teknis, dan *insight* bisnis tim `pecutAI` secara tajam dalam **15 menit tepat** (target latihan: **14 menit 15 detik**, cadangan 45 detik anti-*overtime*) dengan partisipasi aktif **seluruh 4 anggota kelompok**.
- **Aturan Wajib:**
  - Format **PDF** (`16:9`, vektor tajam dari HTML → Headless Chrome).
  - **12 slide inti** (rata-rata ~70 detik/slide) + **2 slide cadangan (Appendix)** khusus untuk menjawab pertanyaan teknis saat Q&A 5 menit.
  - Setiap angka, tabel, dan grafik (`fig1`–`fig4`) harus merujuk langsung ke bab terkait pada `Doc-A`.
- **Desain Pacing 15 Menit & Koreografi 4 Pembicara:**

| Segmen | Pembicara | Slide | Judul & Fokus Inti | Alokasi Waktu |
| :--- | :--- | :---: | :--- | :---: |
| **1. Pembukaan & Bisnis** | **Anggota 1** | 1–3 | Cover, Ringkasan Eksekutif (#1 `0.89882`, *Zero Shake-Up*), Studi Kasus Bisnis & GIPO | **00:00 – 03:30** (3,5 mnt) |
| **2. Forensik Data & FE** | **Anggota 2** | 4–6 | Jebakan Leakage `ID` & CSI, Temuan *Inverted-U* (`fig2`), Rekayasa Fitur & Bukti OVB (`fig3`) | **03:30 – 07:30** (4,0 mnt) |
| **3. Arsitektur Model Final** | **Anggota 3** | 7–9 | Evolusi Eksperimen & Trajektori LB (`fig1`), Arsitektur `EXP_033` (SCAD + 5 Famili), Audit Stabilitas PSI/KS & Threshold (`fig4`) | **07:30 – 11:30** (4,0 mnt) |
| **4. Insight & Penutup** | **Anggota 4** | 10–12 | Interpretasi Fitur & Rekomendasi Strategi Bank–Telko, Validasi *Late* `EXP_034` (`0.89969`), Kesimpulan & Transisi ke Q&A | **11:30 – 15:00** (3,5 mnt) |
| **5. Appendix (Q&A)** | **Semua** | A1–A2 | Rumus Matematis SCAD & Tabel Lengkap Komparasi 5 Tim / 5 Famili | *Hanya dibuka saat Q&A* |

- **Prinsip Desain Slide (ASD-STE100 Visual):**
  - Maksimal **1 pesan utama per slide** dan **<= 4 poin ringkas** per kolom.
  - Tidak ada paragraf panjang; gunakan KPI *cards*, grafik resolusi tinggi (`>= 200 DPI`), dan penanda waktu (`Menit X–Y`) di sudut kanan atas.

---

### 3.3 Doc-C — Playbook Sesi Tanya Jawab 5 Menit (`Defensif` & `Penanya`)

- **Goals:** Memaksimalkan skor *Kemampuan Menjawab Pertanyaan* selama 5 menit saat ditanya oleh **Beta**, serta menjalankan peran penanya resmi secara tajam dan konstruktif untuk **AlphaAnalytics** dan **Terminator**.
- **Desain Bagian 1 — Pertahanan Menghadapi Penanya (`Beta` → `PecutAI`, 5 Menit):**
  - Siapkan **10 skenario pertanyaan kritis** + jawaban terstruktur 30–45 detik (*Kesimpulan → Bukti Angka → Rujukan Slide/HTML*):
    1. Mengapa tidak memakai threshold default `0.50` atau prior `18,67%`, melainkan `q = 42%`?
    2. Bagaimana bukti bahwa tidak ada *data leakage* dari kolom `ID`?
    3. Apa itu *Omitted-Variable Bias* (OVB) pada `X10, X11` dan mengapa memisahkan blok meningkatkan Private LB?
    4. Mengapa menggabungkan 5 famili model (`CatBoost`, `LGBM`, `XGB`, `GAM`, `Two-Tower NAM`) alih-alih 1 model terbaik?
    5. Bagaimana menjamin model tidak *overfit* ke Public LB (30%)? (Bukti: *shake-up* `-0.00046`, `Score PSI = 0.0027`, *Late* `EXP_034 = 0.89969`).
    6. Apa makna bisnis fitur *Inverted-U* pada `X5, X7` bagi operator telekomunikasi dan bank?
    7. Bagaimana pembuktian reproduksibilitas 100% R dan kebijakan Parquet-only?
  - Tetapkan **aturan pembagian penjawab**: pertanyaan dijawab oleh pembicara segmen terkait (Anggota 1–4) maksimal 45 detik agar seluruh tim tampil menguasai materi.
- **Desain Bagian 2 — Bank Pertanyaan Resmi (`PecutAI` sebagai Penanya):**
  - **Untuk `AlphaAnalytics` (Private LB `0.69260`):** Fokus pertanyaan konstruktif pada (1) strategi penanganan ketimpangan kelas 18,67% & pemilihan threshold Balanced Accuracy, (2) deteksi/mitigasi jebakan urutan `ID` pada skema CV, dan (3) fitur paling berpengaruh terhadap *insight* bisnis.
  - **Untuk `Terminator` (Private LB `0.87630`, Rank #2):** Fokus pertanyaan analitis tingkat lanjut pada (1) penyebab selisih/*shake-up* Public vs Private LB mereka, (2) bagaimana mereka menangani pergeseran arah sinyal (`X10, X11`) dan stabilitas *ensemble*, serta (3) bagaimana model mereka diterjemahkan ke strategi akuisisi kanal bank.

---

### 3.4 Doc-D — Panduan & Lembar Kerja Peer-Review Google Form (4×)

- **Goals:** Menjamin tim `pecutAI` menyelesaikan **4 kali pengisian Google Form** (`https://forms.gle/DrWbepvi9H6rZLFT6`) tepat waktu, objektif, dan bernilai tambah bagi 4 kelompok lain.
- **Aturan Wajib:**
  - **Evaluating Group:** `PecutAI`.
  - **4 Presenting Group Wajib Dinilai:** (1) `Terminator`, (2) `DataAlchemists`, (3) `Beta`, (4) `AlphaAnalytics`. *(Dilarang menilai `PecutAI` sendiri).*
  - **Pelaksana:** 1 perwakilan resmi yang ditunjuk (PIC Form) mengisi tepat **setelah masing-masing kelompok menyelesaikan presentasi + Q&A**, berdasarkan kesepakatan cepat 4 anggota.
- **Desain Matriks Rubrik Internal (Skala 1–5 per Dimensi):**
  1. Kualitas Analisis & EDA (deteksi anomali, ketimpangan kelas, bebas *leakage*).
  2. Kualitas Pemodelan & *Feature Engineering* (validasi, pemilihan threshold BA, inovasi).
  3. Interpretasi Hasil & *Insight* Bisnis (relevansi ke kerja sama telko–bank).
  4. Kualitas Visualisasi (keterbacaan grafik, kesesuaian dengan narasi).
  5. Penyampaian Presentasi (kejelasan, partisipasi 4 anggota, kepatuhan waktu 15 menit).
  6. Format *Feedback* Konstruktif: **1 Apresiasi Spesifik + 1 Saran Perbaikan Konkret**.

---

### 3.5 Doc-E — Paket Verifikasi Kaggle & Manifest Pengumpulan H-1

- **Goals:** Menjamin tidak ada kesalahan administratif saat pengumpulan **H-1** maupun kendala teknis saat hari presentasi.
- **Desain Isi Manifest:**
  - Verifikasi status **Private** pada seluruh Kaggle Notebook yang digunakan.
  - Verifikasi pasangan file final yang dikumpulkan H-1:
    - `STA1581_Final_Report_pecutAI_Rank1.html` (ukuran wajar, *self-contained*, semua plot tampil).
    - `STA1581_Presentasi_15Menit_pecutAI_Rank1.pdf` (12 slide inti + 2 appendix, teks tidak terpotong).
  - Salinan cadangan (*backup* lokal + Google Drive/USB) dan *hash* SHA-256 berkas final.
