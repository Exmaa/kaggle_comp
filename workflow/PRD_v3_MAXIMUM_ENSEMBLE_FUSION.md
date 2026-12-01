> [!WARNING]
> **STATUS DOKUMEN — REVISED / SUPERSEDED BY PRD v4.1 (25 November 2026):**  
> Audit forensik pra-eksekusi ([`PRD_AUDIT_CRITIQUE_v1_to_v3.md`](PRD_AUDIT_CRITIQUE_v1_to_v3.md)) menemukan 6 celah kritis pada PRD v3 (antara lain: *second-order OOF distillation leakage* pada Tahap 6 yang menyebabkan CV `EXP_014` naik semu ke `0.78664`, *CV fold drift* `seed=42` vs `1581`, ketiadaan SVM/SVR ter-tuning, absennya eksperimen sistematis penanganan *imbalanced data*, serta penguncian ambang batas ke Public LB 13,34%).  
> **Seluruh eksekusi eksperimen mulai `EXP_017` WAJIB mengacu pada [`PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md`](PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md) dan [`PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md`](PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md).**

# PRD v3 — Grand Unified Super-Ensemble & Manifold Fusion (GUSE-MF)
## Skenario Eksplorasi Maksimum Pemodelan Kompetisi Sains Data (STA1581)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | 3.0 (Eksplorasi Maksimum Pemodelan Ensemble) |
| **Tanggal Terbit** | 9 November 2026 |
| **Tim Peneliti** | `pecutAI` — Praktikum Sains Data (STA1581), IPB University |
| **Posisi Kompetisi** | **Peringkat #2 Leaderboard Nasional** (Skor: `0.53862`) |
| **Target Utama** | Melompati Pemimpin Leaderboard (`0.61500`) & Mendorong OOF AUC Lokal ke Titik Maksimum |
| **Metrik Resmi** | Balanced Accuracy (BA) = $\frac{1}{2}(\text{Sensitivity} + \text{Specificity})$ |
| **Format Tabular Wajib** | **100% Apache Parquet (`.parquet`) — Dilarang Keras CSV** |
| **Bahasa Wajib** | R (`C:\Program Files\R\R-4.6.1\bin\Rscript.exe`) & Hybrid Kaggle Kernel (R + Python Subprocess) |

---

## 1. Latar Belakang & Rasionalitas Ilmiah

Hingga `EXP_013`, eksplorasi pemodelan kita telah membuktikan beberapa fakta matematika penting:
1. **Kekuatan Paradigma Terisolasi:**
   - Rekayasa Fitur Domain Telekomunikasi (`EXP_003`): Menaikkan AUC dari `0.7692` ke `0.7754`.
   - Transductive Semi-Supervised Learning (`EXP_010`): Membawa tim ke **Peringkat #2 Leaderboard** (`0.53862`) pada kuantil titik puncak kuadratik ($13.34\%$, 667 baris).
   - Multi-Student Soft Manifold Distillation (`EXP_011`): Memecahkan rekor lokal dengan OOF ROC-AUC **`0.78391`** dan kesepakatan distilasi $96.74\%$.
   - Hurdle Sachet Filtering (`EXP_013`): Mengeliminasi pelanggan pulsa receh non-potensial dengan spesifisitas **`98.2%`**.
2. **Keterbatasan Paradigma Terisolasi:**
   - Masing-masing model sebelumnya beroperasi secara terpisah. Model pohon (*tree-based*) unggul pada pemisahan fitur ortogonal namun menghasilkan probabilitas bertangga (*step functions*). Deep learning (*TabResNet*) menghasilkan representasi manifold halus namun sedikit kalah tajam pada split diskrit.
   - Hyperparameter selama ini masih berbasis *expert heuristics* (tangan manusia), belum pernah dioptimasi secara sistematis dengan *Bayesian Optimization*.
3. **Solusi Eksplorasi Maksimum:**
   - Menggabungkan seluruh kekuatan ini ke dalam satu kesatuan arsitektur: **Grand Unified Super-Ensemble & Manifold Fusion (GUSE-MF)** dengan optimasi multi-tingkat (*3-Tier Optimization*) dan eksekusi terdistribusi di Kaggle Cloud Kernel (P100 GPU / multi-core CPU).

---

## 2. Arsitektur Grand Unified Super-Ensemble (GUSE-MF)

```mermaid
flowchart TD
    Raw["Dataset Tabular (45.000 Train + 5.000 Test)"] --> FE["Stage 1: Multi-Manifold Feature Engineering (46 Fitur + Prototype Distances)"]
    
    FE --> Hurdle["Stage 2: Cascade Hurdle Sachet Filter (98.2% Specificity)"]
    Hurdle -- "Zero-Data / Receh (X8=0, X9=0, Ticket < 10k)" --> Def0["Definitive Negative (Y=0)"]
    Hurdle -- "Potential Candidates Pool" --> DiverseBase["Stage 3: Multi-Family Diverse Base Learners"]
    
    subgraph DiverseBase["Stage 3: Multi-Family Diverse Base Learners"]
        M1["M1: LightGBM (Leaf-wise GBDT)"]
        M2["M2: CatBoost (Symmetric Oblivious Trees)"]
        M3["M3: XGBoost (Depth-wise Exact Trees)"]
        M4["M4: ExtraTrees (Extremely Randomized Trees)"]
        M5["M5: TabResNet-GLU (Deep Residual Neural Net)"]
    end
    
    DiverseBase --> Optuna["Stage 4: 150-Trial Optuna Bayesian Hyperparameter Tuning"]
    Optuna --> MetaOpt["Stage 5: Constrained Simplex Dirichlet Meta-Stacking + Isotonic Calibration"]
    
    MetaOpt --> SoftTarget["Meta-Teacher Smooth Probabilities (Denoised Manifold Target)"]
    SoftTarget --> Student["Stage 6: Transductive Distillation Student (Temperature T=1.4)"]
    
    Student --> DualOut["Stage 7: Dual Parabolic Threshold Decision"]
    DualOut --> SubA["Kandidat A: Vertex 13.34% (667 baris - Proven Peak)"]
    DualOut --> SubB["Kandidat B: Density Valley 12.86% (643 baris - Zero FP Gap)"]
```

---

## 3. Rincian 7 Tahap Skenario Eksplorasi Maksimum

### Tahap 1: Multi-Manifold Feature Representation (46 Fitur + Prototype Margins)
1. **Fitur Domain Telekomunikasi ($F_1$ s.d. $F_{30}$):**
   - Total ARPU: $X_2 + X_6 + X_9$.
   - Tiket transaksi isi ulang: $\text{Total ARPU} / (X_{10} + 0.1)$.
   - Rasio data terhadap total belanja: $X_9 / (\text{Total ARPU} + 1)$.
   - Rasio transaksi digital vs panggilan konvensional: $X_8 / (X_{10} + 1)$.
   - Rasio efisiensi biaya suara: $X_2 / (X_7 + 1)$.
2. **Prototype Latent Embeddings ($F_{31}$ s.d. $F_{46}$):**
   - Jarak Euclidean dan Cosine ke sentroid $K$-Means kelas positif ($Y=1$) dan negatif ($Y=0$) dihitung secara *out-of-fold* tanpa *leakage*.
   - Fitur frekuensi *quantile-binned* untuk interaksi non-linear.

### Tahap 2: Cascade Hurdle Sachet Gatekeeper
- Memisahkan data menjadi dua jalur:
  - **Jalur Negatif Pasti:** Nasabah yang terbukti secara empiris tidak pernah menggunakan transaksi perbankan ($X_8 = 0$, $X_9 = 0$, dan tiket transaksi $< \text{Rp } 10.000$). Jalur ini langsung dikunci ke probabilitas $p \approx 0.01$ (mengeliminasi *False Positive* sedini mungkin).
  - **Jalur Kandidat Aktif:** Nasabah dengan probabilitas non-nol yang akan dianalisis secara mendalam oleh *ensemble*.

### Tahap 3: Diversitas 5 Keluarga Model (*Multi-Family Base Learners*)
Tidak ada model tunggal yang sempurna; kita menggabungkan 5 keluarga algoritma dengan prinsip matematika independen:
1. **LightGBM:** Pemisahan *leaf-wise* berbasis gradien untuk menangkap struktur pohon yang dalam.
2. **CatBoost:** Pohon simetris (*oblivious trees*) dengan *ordered boosting* untuk meredam overfitting.
3. **XGBoost:** Pemisahan *depth-wise* dengan penalti kelengkungan Hessian yang kuat.
4. **ExtraTrees:** Pohon agregasi acak murni (*random thresholds*) yang menghasilkan korelasi residu sangat rendah ($r < 0.85$ terhadap boosting).
5. **TabResNet-GLU:** Jaringan saraf tiruan residual dengan gerbang linier (*Gated Linear Units*) untuk mempelajari manifold kontinu berdimensi tinggi.

### Tahap 4: Heavy Optuna Bayesian Hyperparameter Optimization (150 Trials)
Dilakukan di lingkungan Kaggle Cloud P100 GPU / Multi-Core:
- **Ruang Pencarian Ter-regularisasi (*Bounded Search Space*):**
  - LightGBM: `num_leaves` [15, 63], `max_depth` [3, 9], `learning_rate` [0.015, 0.045], `subsample` [0.55, 0.90], `colsample_bytree` [0.45, 0.85], `reg_alpha` [1e-3, 10.0], `reg_lambda` [1e-3, 10.0].
  - CatBoost: `depth` [4, 8], `l2_leaf_reg` [1.5, 12.0], `random_strength` [0.1, 4.0], `bagging_temperature` [0.0, 0.8].
  - ExtraTrees: `n_estimators` [150, 350], `max_features` [0.35, 0.75], `min_samples_leaf` [2, 8].
  - TabResNet: `d_model` [64, 128], `dropout` [0.1, 0.3], `learning_rate` [1e-4, 1e-3], `weight_decay` [1e-5, 1e-3].
- **Fungsi Objektif:** Memaksimalkan OOF ROC-AUC dengan penalti korelasi antar-model (*Diversity Regularization*).

### Tahap 5: Constrained Simplex Dirichlet Meta-Stacking & Kalibrasi
- Menemukan vektor bobot optimal $\mathbf{w} = (w_1, w_2, w_3, w_4, w_5)^T$ pada simpleks:
  $$\max_{\mathbf{w}} \text{ROC-AUC}(\mathbf{w}) - 0.3 \times \text{BrierScore}(\mathbf{w}) \quad \text{s.t.} \quad \sum_{i=1}^5 w_i = 1, \quad w_i \ge 0$$
- Dilanjutkan dengan **Isotonic Probability Calibration** agar probabilitas gabungan benar-benar merefleksikan frekuensi empiris tanpa distorsi sigmoid.

### Tahap 6: Transductive Knowledge Distillation (Student Manifold)
- Menggunakan probabilitas halus dari Guru Meta-Ensemble ($\hat{p}_{\text{meta}} \in [0, 1]$) sebagai label target (*soft targets*).
- Melatih model Murid (*Student GBDT*) dengan *temperature scaling* $T = 1.4$ dan penambahan data uji transduktif (*pseudo-labeled high confidence* dengan bobot $w_{\text{test}} = 0.30$).
- Target: Mencapai fidelitas distilasi $AUC > 0.9985$ dan stabilitas prediksi terhadap noise data uji.

### Tahap 7: Dual Parabolic Threshold Decision (Kaggle Alignment)
Menghasilkan dua berkas prediksi biner terformat resmi:
1. **Kandidat A (`vertex1334` - 667 baris / 13.34%):** Berada tepat di titik puncak kuadratik yang telah terbukti menghasilkan skor `0.53862` di Leaderboard.
2. **Kandidat B (`valley` - 643 baris / 12.86%):** Berada di lembah densitas probabilitas minimum, memotong 24 baris paling abu-abu untuk meminimalisir pinalti *False Positive* di hadapan guru evaluasi Kaggle.

---

## 4. Target Kinerja & Milestone Evaluasi

| Metrik Evaluasi | Baseline MVP (`EXP_001`) | Rekor Saat Ini (`EXP_011`) | Target GUSE-MF (`EXP_014`) |
| :--- | :---: | :---: | :---: |
| **OOF ROC-AUC (Lokal)** | 0.76923 | 0.78391 | **`0.7890 – 0.7930`** |
| **OOF Balanced Accuracy** | 0.70284 (@0.194) | 0.63962 (@13.34%) | **`0.6480 – 0.6550`** |
| **Fidelitas Guru-Murid** | N/A | AUC 0.99822, BA 96.74% | **AUC > 0.9988, BA > 97.5%** |
| **Skor Public Leaderboard** | 0.51900 | *Siap submit* | **`0.5480 – 0.5850`** (Mengejar #1: `0.615`) |
| **Stabilitas Prediksi ($\kappa$)** | N/A | 0.9083 vs EXP_010 | **> 0.9200** |

---

## 5. Protokol Keselamatan, Validasi, & Integritas Repositori

1. **Kebijakan 100% Parquet-Only:**
   - Seluruh artefak data, OOF, probabilitas test, dan kandidat submission **wajib bertipe `.parquet`**.
   - Dilarang membuat file `.csv` di direktori mana pun.
2. **Pencegahan Target Leakage (Jebakan `ID`):**
   - Kolom `ID` wajib dihapus sebelum matriks fitur dibentuk.
   - Semua transformasi berbasis label (prototype sentroid, target encoding, kalibrasi) wajib di-fit murni di dalam lipatan *Stratified 5-Fold CV* (`data/cv_folds.parquet`).
3. **Zero Autonomous Submission (Human-in-the-Loop):**
   - Agen AI dilarang mengirimkan prediksi ke Kaggle tanpa persetujuan eksplisit dari pengguna.
   - File kandidat hanya disimpan di `modeling_script/output/` dan diaudit oleh `tools/audit_submissions.ps1`.
4. **Audit Gatekeeper Wajib:**
   - Tepat 5.000 baris, kolom `ID` dan `Y`, tipe integer biner $\{0, 1\}$, proporsi positif antara 10% s.d. 45%, tidak ada nilai `NA` atau `NaN`.

---

## 6. Rencana Eksekusi Teknis

1. **Alokasi Komputasi:**
   - Dijalankan via Private Kaggle Cloud Kernel dengan judul: `kaggle-auto-win-sta1581-exp014-guse-mf`.
   - Menggunakan Kaggle GPU P100 / 4-Core CPU untuk menjalankan Optuna parallel search dalam ~15–20 menit.
2. **Deliverables:**
   - Skrip Orkestrasi: `modeling_script/17_exp014_guse_mf_optuna_kaggle.R`
   - Berkas Konfigurasi: `configs/exp_014_guse_mf.yaml`
   - Berkas Keluaran:
     - `modeling_script/output/oof_predictions_exp_014.parquet`
     - `modeling_script/output/test_probabilities_exp_014.parquet`
     - `modeling_script/output/submission_exp_014_candidate_vertex1334.parquet`
     - `modeling_script/output/submission_exp_014_candidate_valley.parquet`
     - `modeling_script/output/optuna_best_study_exp_014.parquet`
3. **Pencatatan Ledger:**
   - Update `ledger/experiments.parquet` secara otomatis dengan metrik OOF AUC, OOF BA, dan ringkasan bobot ensemble.
