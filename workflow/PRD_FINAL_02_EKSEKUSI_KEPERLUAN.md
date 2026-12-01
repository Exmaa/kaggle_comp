# PRD FINAL 02 — Runbook Eksekusi untuk Tiap Dokumen Keperluan (`KAGGLE_AUTO_WIN`)

| Atribut | Nilai |
| :--- | :--- |
| **Kode Dokumen** | `PRD-FINAL-02` (Eksekusi) |
| **Proyek / Tim** | Praktikum Sains Data (`STA1581`) — Tim **pecutAI** (Juara #1 Private LB: `0.89882`) |
| **Tanggal Penyusunan** | 30 November 2026 |
| **Acuan Desain** | [`PRD_FINAL_01_GOALS_DAN_DESAIN_KEPERLUAN.md`](PRD_FINAL_01_GOALS_DAN_DESAIN_KEPERLUAN.md) |
| **Acuan Evaluasi** | [`PRD_FINAL_03_EVALUASI_KEPERLUAN.md`](PRD_FINAL_03_EVALUASI_KEPERLUAN.md) |

---

## 1. Alur Kerja Eksekusi End-to-End (H-2 s.d. Hari Rabu)

```mermaid
flowchart TD
    E0["Tahap 0: Kunci Artefak & Peran 4 Anggota"] --> E1["Tahap 1: Build Doc-A (Laporan .Rmd -> .html)"]
    E1 --> E2["Tahap 2: Build Doc-B (Slide 15 Menit .html -> .pdf)"]
    E2 --> E3["Tahap 3: Susun Doc-C (Playbook Q&A 5 Menit) & Doc-D (Rubrik Form 4x)"]
    E3 --> E4["Tahap 4: Audit Evaluasi (PRD-FINAL-03) & Gladi Resik 15m + 5m"]
    E4 --> E5["Tahap 5: Pengumpulan H-1 (Doc-E Manifest)"]
    E5 --> E6["Tahap 6: Eksekusi Hari Rabu (Presentasi, Q&A, 4x Peer-Review)"]
```

---

## 2. Pembagian Peran Eksekusi (4 Anggota Tim `pecutAI`)

Tetapkan nama 4 anggota ke 4 peran tetap sebelum memulai eksekusi:

| Peran | Tanggung Jawab Dokumen | Segmen Presentasi (15 mnt) | Tugas Tambahan Hari Rabu |
| :--- | :--- | :--- | :--- |
| **Anggota 1 (Lead & Narasi Bisnis)** | Koordinasi `Doc-E` (Manifest H-1) + Bab 1 & 6 `Doc-A` | Slide 1–3 (`00:00–03:30`) | Pengendali transisi pembicara & moderator internal Q&A |
| **Anggota 2 (EDA & Feature Eng.)** | Bab 2–3 `Doc-A` + `fig2`, `fig3` + Slide 4–6 `Doc-B` | Slide 4–6 (`03:30–07:30`) | Penanya utama untuk **AlphaAnalytics** |
| **Anggota 3 (Modeling & Validasi)** | Bab 4–5 `Doc-A` + `fig1`, `fig4` + Slide 7–9 `Doc-B` | Slide 7–9 (`07:30–11:30`) | Penanya utama untuk **Terminator** + penjawab teknis OVB/SCAD |
| **Anggota 4 (Insight, QA & Form)** | Penyusun `Doc-C`, `Doc-D` + Slide 10–12 `Doc-B` | Slide 10–12 (`11:30–15:00`) | **PIC Pengisi Google Form Peer-Review (4×)** & *Timekeeper* |

---

## 3. Runbook Eksekusi per Dokumen Keperluan

### 3.1 Eksekusi Doc-A — Laporan Sintaks Lengkap RMarkdown (`.Rmd` → `.html`)

**Tujuan Eksekusi:** Menutup `GAP-02` dengan memastikan seluruh plot (`fig1`–`fig4`), tabel output, dan penjelasan sintaks R terkompilasi utuh menjadi satu berkas `.html` *self-contained*.

1. **Verifikasi Aset Plot & Data Parquet:**
   - Pastikan 4 gambar di `reports/figures/` tersedia dan terbaru (`fig1` s.d. `fig4`), serta seluruh data input dibaca dari `.parquet` via `nanoparquet::read_parquet()`.
   - Jalankan ulang pembangkit grafik bila ada angka yang berubah:
     ```powershell
     & "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" reports/build_sta1581_report.R
     ```
2. **Perbarui `reports/STA1581_Final_Report_pecutAI_Rank1.Rmd`:**
   - Tambahkan blok narasi penjelasan di atas setiap *code chunk* (alasan metode, parameter, dan interpretasi output).
   - Pastikan `self_contained: true` aktif pada YAML header `html_document`.
   - Tanamkan seluruh 4 grafik presentasi (`knitr::include_graphics("figures/fig1_...")` s.d. `fig4`) beserta kode pembangkit atau verifikasi datanya di bab masing-masing.
   - Tambahkan **Bab 6 (Interpretasi Bisnis & Rekomendasi Aksi)** dan **Tabel Final Private Leaderboard 5 Tim** yang identik dengan slide.
3. **Render Ulang HTML via Rscript:**
   ```powershell
   & "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" -e "rmarkdown::render('reports/STA1581_Final_Report_pecutAI_Rank1.Rmd', output_file = 'STA1581_Final_Report_pecutAI_Rank1.html')"
   ```
4. **Verifikasi Output:** Buka `reports/STA1581_Final_Report_pecutAI_Rank1.html` di browser lokal secara *offline* untuk memastikan tidak ada gambar rusak (*broken image*), rumus LaTeX gagal render, atau kode terpotong.

---

### 3.2 Eksekusi Doc-B — Slide Presentasi 15 Menit (`.pdf`)

**Tujuan Eksekusi:** Menutup `GAP-01` dengan mengubah dek 20 menit (16 slide) menjadi dek ketat **15 menit** (12 slide inti + 2 slide Appendix) dengan penanda **4 pembicara**.

1. **Perbarui Skrip Pembangun Slide (`reports/build_sta1581_slides.R`):**
   - Ubah judul/metadata cover dari `20 Menit` menjadi `15 Menit Presentasi + 5 Menit Sesi Tanya Jawab`.
   - Padatkan 16 slide menjadi **12 slide inti** sesuai tabel alokasi waktu pada `PRD-FINAL-01` Bagian 3.2.
   - Cantumkan label pembicara (`Pembicara 1` s.d. `Pembicara 4`) dan target menit (`Menit 0–3.5`, `3.5–7.5`, `7.5–11.5`, `11.5–15`) pada *header* setiap slide.
   - Pindahkan detail rumus panjang dan tabel pembanding penuh ke **Slide A1–A2 (Appendix Q&A)** agar alur utama tidak padat.
   - Pastikan seluruh 4 grafik (`fig1`–`fig4`) tertanam via Base64 PNG dengan ukuran teks terbaca dari jarak proyektor.
2. **Generate HTML Slide & Ekspor Vector PDF:**
   ```powershell
   & "C:\Program Files\R\R-4.6.1\bin\Rscript.exe" reports/build_sta1581_slides.R
   ```
   Lalu ekspor ke PDF (`reports/STA1581_Presentasi_15Menit_pecutAI_Rank1.pdf`) melalui Headless Chrome (`--print-to-pdf` tanpa margin/header-footer browser).
3. **Verifikasi Visual PDF:** Periksa setiap halaman PDF (1–14) untuk memastikan tidak ada *text overflow*, halaman kosong tambahan, atau grafik terpotong.

---

### 3.3 Eksekusi Doc-C — Playbook Sesi Tanya Jawab 5 Menit

**Tujuan Eksekusi:** Menutup `GAP-03` agar tim siap penuh menghadapi **Beta** dan bertanya terarah kepada **AlphaAnalytics** dan **Terminator**.

1. **Buat File `reports/STA1581_Playbook_QA_5Menit_pecutAI.md`:**
   - **Bagian A (Defensif vs Beta):** Tulis 10 pertanyaan tersulit yang mungkin diajukan Beta + jawaban 3 kalimat (*Klaim → Bukti Numerik → Nomor Slide/Appendix*) + nama penjawab utama (Anggota 1–4).
   - **Bagian B (Penanya untuk AlphaAnalytics):** Siapkan 2 pertanyaan utama + 1 pertanyaan cadangan (siapkan untuk disampaikan oleh Anggota 2 dalam waktu <= 30 detik per pertanyaan).
   - **Bagian C (Penanya untuk Terminator):** Siapkan 2 pertanyaan utama + 1 pertanyaan cadangan terkait stabilitas Private LB & metode *ensemble* (disampaikan oleh Anggota 3).
2. **Latihan Simulasi Q&A (5 Menit):**
   - Lakukan 1 sesi *mock Q&A* internal: Anggota 4 membacakan 5 pertanyaan acak sebagai "Tim Beta", sementara Anggota 1–3 menjawab dengan *stopwatch* (maksimal 45 detik per jawaban).

---

### 3.4 Eksekusi Doc-D — Panduan & Lembar Kerja Peer-Review Google Form (4×)

**Tujuan Eksekusi:** Menutup `GAP-04` agar penilaian terhadap 4 kelompok lain objektif, cepat, dan lengkap.

1. **Buat File `reports/STA1581_Peer_Review_Rubric_4Kelompok.md`:**
   - Cantumkan tautan resmi: `https://forms.gle/DrWbepvi9H6rZLFT6`.
   - Sediakan 4 blok pencatatan terpisah untuk: (1) `Terminator`, (2) `DataAlchemists`, (3) `Beta`, (4) `AlphaAnalytics`.
   - Setiap blok memuat 5 skor cepat (Analisis, Pemodelan, Interpretasi, Visualisasi, Penyampaian) + 2 baris draf *feedback* (*Kelebihan* & *Saran Konstruktif*).
2. **Protokol Pengisian Hari Rabu (PIC: Anggota 4):**
   - Selama kelompok lain presentasi, 4 anggota mencatat poin penting di grup chat internal tim.
   - Tepat setelah sesi Q&A kelompok tersebut selesai, Anggota 4 merangkum kesepakatan dalam 1 menit dan langsung men-submit form dengan:
     - `Evaluating Group` = **PecutAI**
     - `Presenting Group` = **[Nama Kelompok Penyaji]**
   - Ambil *screenshot* konfirmasi `"Your response has been recorded"` untuk setiap 1 dari 4 submit (total 4 bukti).

---

### 3.5 Eksekusi Doc-E — Paket Verifikasi Kaggle & Pengumpulan H-1

1. **Audit Kepatuhan Repositori & Zero-CSV:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools/audit_submissions.ps1
   ```
2. **Cek Status Kaggle Notebook:** Pastikan seluruh notebook kompetisi pada akun tim berstatus **Private** dan submission final `0.89882` tercatat rapi.
3. **Buat `reports/STA1581_H1_Submission_Manifest.md`:** Catat nama file final (`.html` dan `.pdf`), ukuran berkas, waktu *build*, dan *hash* SHA-256:
   ```powershell
   Get-FileHash reports/STA1581_Final_Report_pecutAI_Rank1.html, reports/STA1581_Presentasi_15Menit_pecutAI_Rank1.pdf -Algorithm SHA256
   ```
4. **Pengumpulan H-1:** Unggah kedua file final (`.html` dan `.pdf`) ke portal pengumpulan kuliah maksimal **H-1 pukul 21:00 WIB** (memberi cadangan 3 jam dari batas tengah malam), lalu simpan salinan *offline* di 2 laptop anggota + USB.

---

## 4. Jadwal Eksekusi Ketat (H-2 s.d. Hari Rabu)

| Waktu | Tahap | Output Wajib | PIC |
| :--- | :--- | :--- | :--- |
| **H-2 Malam (30 Nov)** | Kunci desain (`PRD-FINAL-01..03`) & mulai perbaiki `Doc-A` + `Doc-B` | Draft `.Rmd` lengkap 4 plot & skrip slide 15 menit | Anggota 2 & 3 |
| **H-1 Pagi–Siang (1 Des)** | Render final `Doc-A` (`.html`) & `Doc-B` (`.pdf`); susun `Doc-C` & `Doc-D` | Seluruh 4 dokumen selesai | Semua Anggota |
| **H-1 Sore (1 Des)** | Audit evaluasi penuh (`PRD-FINAL-03`) + **2× Gladi Resik** (15m + 5m Q&A) | Log waktu <= 14:30 & 0 *gate* gagal | Semua Anggota |
| **H-1 Malam (<= 21:00)** | Finalisasi `Doc-E` & **Pengumpulan Resmi H-1** (`.html` + `.pdf`) | Bukti unggah H-1 & *backup* 2 perangkat | Anggota 1 |
| **Hari Rabu (Hari H)** | Presentasi 15m + Q&A 5m (vs Beta) + Penanya (AlphaAnalytics & Terminator) + 4× Google Form | Selesai tepat waktu & 4 bukti submit form | Semua Anggota (Form: Anggota 4) |
