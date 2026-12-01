# Manifest Pengumpulan H-1 & Hasil Audit Quality Gate — Tim `pecutAI` (`STA1581`)

| Atribut | Nilai |
| :--- | :--- |
| **Tim / Peringkat Final** | **pecutAI** — Juara **#1 Final Private Leaderboard (`0.89882`)** |
| **Kompetisi Kaggle** | [Data Science Competition 2026](https://www.kaggle.com/competitions/data-science-competition-2026) |
| **Waktu Build & Audit** | 30 November 2026 (21:58 WIB) |
| **Target Pengumpulan** | **H-1** sebelum hari presentasi (Rabu) |

---

## 1. Daftar Berkas Final Pengumpulan H-1 (Wajib Diunggah)

| Kode | Berkas Final | Ukuran | SHA-256 |
| :---: | :--- | :---: | :--- |
| **Doc-A** | `reports/STA1581_Final_Report_pecutAI_Rank1.html` | `1394.6 KB` | `CE73E7688C19256ED635E561EE5AFD4C8C22A6B73B17D3FA250A0F31A581DDEE` |
| **Doc-B** | `reports/STA1581_Presentasi_pecutAI.pdf` | `716.4 KB` | `2A5953C0BC70AF8C9E5761CD148AE70671CDA6F3DBBA88EC80CE0983CDA9FB52` |

### Berkas Pendukung Hari Rabu (Internal Tim)
- **Doc-C (Playbook Q&A 5 Menit):** `reports/STA1581_Playbook_QA_5Menit_pecutAI.md`
- **Doc-D (Rubrik Peer-Review 4× Google Form):** `reports/STA1581_Peer_Review_Rubric_4Kelompok.md`

---

## 2. Hasil Audit Quality Gate (`PRD-FINAL-03`)

| Gate | Pemeriksaan | Status | Bukti Terverifikasi |
| :--- | :--- | :---: | :--- |
| **QA-A1..A5** | Laporan RMarkdown HTML *self-contained*, 100% R + Parquet, narasi tiap blok, paritas 4 grafik (`fig1`–`fig4`). | **PASS** | Render `21/21` chunks sukses; 4 gambar PNG Base64 tertanam utuh; `Exact Match 100%` terhadap `submission_exp033_wave1_champion.parquet`. |
| **QA-B2..B4** | Slide PDF bersih identitas `Tim pecutAI` (15 slide inti + 3 Appendix = 18 halaman), bebas *buzzword*, ASD-STE100, 14 referensi ilmiah, konsistensi angka 100%. | **PASS** | Ekspor Headless Chrome `16:9` vektor bersih (`716.4 KB`, 18 halaman, diaudit visual seluruh halaman). |
| **QA-C1..C3** | Playbook Q&A 5 menit (10 jawaban defensif vs **Beta** + pertanyaan resmi untuk **AlphaAnalytics** & **Terminator**). | **PASS** | Tersedia pada `STA1581_Playbook_QA_5Menit_pecutAI.md`. |
| **QA-D1** | Lembar kerja Peer-Review 4× (`https://forms.gle/DrWbepvi9H6rZLFT6`) untuk 4 kelompok lain (`Evaluating Group: PecutAI`). | **PASS** | Tersedia pada `STA1581_Peer_Review_Rubric_4Kelompok.md`. |
| **QA-E1** | Audit Zero-CSV & Zero-Leakage (`tools/audit_submissions.ps1`). | **PASS** | `0` file `.csv` di repositori; kredensial aman. |

---

## 3. Checklist Tindakan Manusia (Tim `pecutAI`) Sebelum & Saat Hari Rabu

- `[ ]` **QA-B1 (Gladi Resik):** Jalankan 2× simulasi presentasi 4 pembicara dengan *stopwatch* (target **<= 14 menit 30 detik**) + 1× *mock Q&A* 5 menit.
- `[ ]` **QA-E2 (Kaggle):** Verifikasi seluruh Kaggle Notebook pada akun tim berstatus **Private**.
- `[ ]` **QA-E3 (Pengumpulan H-1):** Unggah `STA1581_Final_Report_pecutAI_Rank1.html` dan `STA1581_Presentasi_pecutAI.pdf` ke portal kuliah maksimal H-1, lalu simpan *backup* di 2 laptop + USB.
- `[ ]` **QA-D2 (Hari Rabu):** Submit Google Form Peer-Review (`https://forms.gle/DrWbepvi9H6rZLFT6`) tepat **4 kali** (untuk `Terminator`, `DataAlchemists`, `Beta`, `AlphaAnalytics`) oleh 1 perwakilan tim (Anggota 4) dan simpan 4 *screenshot* konfirmasi.
