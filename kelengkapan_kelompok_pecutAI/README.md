# Kelengkapan Final Kelompok `pecutAI` — STA1581 Data Science Competition 2026

Sub-repositori ini menghimpun seluruh **data**, **skrip**, **model & hasil eksperimen**, serta **laporan dan materi presentasi** Tim **pecutAI** untuk tugas akhir Praktikum Sains Data (`STA1581`) — IPB University.

---

## 1. Ringkasan Hasil Akhir Kaggle

- **Peringkat Final Private Leaderboard:** **#1 `pecutAI` (`0.89882` Balanced Accuracy)**
- **Skor Public Leaderboard Champion (`EXP_033`):** `0.89928` (`submission_exp033_wave1_champion.parquet`, 42% positif)
- **Kompetisi:** [Data Science Competition 2026](https://www.kaggle.com/competitions/data-science-competition-2026)

### Progresi Model Utama

| Eksperimen | Arsitektur / Metode | Public BA | Keterangan |
| :--- | :--- | :---: | :--- |
| `EXP_024F` | PowerSqrt Core-6 + X5/X7 negatif | `0.85400` | Zero-shot `Top 35%` |
| `EXP_026` | Block-Decoupled 45k 5-Fam + MaxMin OR-AND | `0.87916` | In-distribution `PSI = 0.0013` |
| `EXP_027B` | 10-Fold 7-Fam SOTA Block-Decoupled + Inverted-U | `0.88666` | `Top 42%` |
| `EXP_029` | Unified 5-Paradigm Cross17 + Born-Again 50k | `0.88685` | `Top 40%` |
| `EXP_030` | SCAD Zero-OVB 4-Fam Alternating Backfit | `0.89867` | `Top 41%` |
| `EXP_033` | **SCAD 8-Round Converged 5-Fam + Two-Tower PyTorch NAM** | **`0.89928`** | **Champion (`#1 Private LB: 0.89882`)** |

---

## 2. Struktur Sub-Repositori

```text
kelengkapan_kelompok_pecutAI/
├── 01_data/                        # Dataset utama (.parquet) & submission final champion
│   ├── training_data_tugas_praktikum_DataScience.parquet
│   ├── testing_data_tugas_praktikum_DataScience.parquet
│   ├── cv_folds.parquet
│   ├── submission.parquet
│   └── submission_final_champion.parquet
├── 02_scripts/                     # Seluruh kode sumber R, Python, dan konfigurasi YAML
│   ├── R/                          # Utilitas metrik, simulasi guru, stabilitas prediksi
│   ├── eda_script/                 # Skrip EDA & laporan EDA RMarkdown/HTML
│   ├── feature_engineering_script/ # Skrip rekayasa fitur & seleksi variabel
│   ├── modeling_script/            # Skrip pemodelan R (MVP s.d. EXP_017)
│   ├── python_pipeline/            # Skrip & kernel Kaggle Python (EXP_020 s.d. EXP_034)
│   └── configs/                    # Konfigurasi eksperimen YAML
├── 03_model_dan_hasil/             # Artefak hasil keseluruhan model (.parquet)
│   ├── ledger/                     # Catatan seluruh eksperimen & riwayat submission
│   ├── modeling_outputs/           # OOF predictions, test probabilities, benchmark & submissions
│   └── fe_outputs/                 # Fitur hasil feature engineering
└── 04_laporan_dan_presentasi/      # Kelengkapan pengumpulan H-1 & presentasi hari H
    ├── STA1581_Final_Report_pecutAI_Rank1.html
    ├── STA1581_Final_Report_pecutAI_Rank1.Rmd
    ├── STA1581_Presentasi_pecutAI.pdf
    ├── STA1581_Presentasi_15Menit_pecutAI_Rank1.pdf
    ├── STA1581_Presentasi_20Menit_pecutAI_Rank1.pdf
    ├── STA1581_H1_Submission_Manifest.md
    ├── STA1581_Playbook_QA_5Menit_pecutAI.md
    ├── STA1581_Peer_Review_Rubric_4Kelompok.md
    ├── build_sta1581_report.R
    ├── build_sta1581_slides.R
    └── figures/
```

---

## 3. Cara Akses & Penggunaan untuk Anggota Tim

1. **Tarik pembaruan dari GitHub:**
   ```bash
   git pull origin main
   ```
2. **Membaca file `.parquet` di R:**
   ```r
   library(nanoparquet)
   train <- read_parquet("kelengkapan_kelompok_pecutAI/01_data/training_data_tugas_praktikum_DataScience.parquet")
   exp_ledger <- read_parquet("kelengkapan_kelompok_pecutAI/03_model_dan_hasil/ledger/experiments.parquet")
   sub_ledger <- read_parquet("kelengkapan_kelompok_pecutAI/03_model_dan_hasil/ledger/submissions.parquet")
   ```
3. **Berkas Pengumpulan H-1:**
   - Laporan HTML: `04_laporan_dan_presentasi/STA1581_Final_Report_pecutAI_Rank1.html`
   - Slide PDF: `04_laporan_dan_presentasi/STA1581_Presentasi_pecutAI.pdf`
   - Playbook Q&A & Rubrik Peer-Review tersedia di `04_laporan_dan_presentasi/`.

> **Catatan Kebijakan Repositori:** Seluruh data disimpan dalam format Apache Parquet (`.parquet`, bebas `.csv`), dan tidak ada kredensial (`.env` atau `kaggle.json`) di dalam repositori ini.
