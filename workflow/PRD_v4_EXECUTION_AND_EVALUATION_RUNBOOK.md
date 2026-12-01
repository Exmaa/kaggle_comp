# PRD Eksekusi & Kerangka Evaluasi (`EXP_017` — Kaggle Cloud Non-Submission Runbook)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Eksperimen** | `EXP_017` — Multi-Paradigm Imbalanced Ensemble (Non-Linear + Tuned SVM/SVR + Non-Parametric + Parametric + Neural) |
| **PRD Induk** | [`PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md`](PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md) |
| **Mode Eksekusi** | **Kaggle Cloud Private Kernel — NON-SUBMISSION (`isPrivate = true`, 0 submit Kaggle)** |
| **Target Kernel Slug** | `emanxaaa/sta1581-exp017-imbalanced-svm-svr-ensemble` |
| **Hardware Kaggle** | GPU P100/T4 (`EnableGpu = true`) + 4 vCPU + 16–30 GB RAM |
| **Skrip Orkestrasi** | `modeling_script/20_exp017_imbalanced_svm_svr_multi_family_kaggle.R` |
| **Konfigurasi YAML** | `configs/exp_017_imbalanced_svm_svr_multi_family.yaml` |
| **Estimasi Runtime** | 7 – 14 menit di Kaggle Cloud (jauh di bawah batas 9 jam kernel) |

---

## 1. Alur Eksekusi End-to-End (Runbook Operasional)

```mermaid
flowchart TD
    S0["Tahap 0: Pre-Flight Audit & Syntax Check Lokal"] --> S1["Tahap 1: Push Private Kernel via tools/kaggle_run.ps1 (NON-SUBMISSION)"]
    S1 --> S2["Tahap 2: Kaggle Container R Bootstrap + Verifikasi Fold SHA-256 feb32c5146ef34de"]
    S2 --> S3["Tahap 3: Rekayasa 30 Fitur Terkurasi + Dual Preprocessing (Raw & In-Fold RankGauss)"]
    S3 --> S4["Tahap 4: 5-Fold In-Fold Imbalanced Ablation (6 Strategi) + Tuning SVM & SVR"]
    S4 --> S5["Tahap 5: 5-Fold Pelatihan 5 Makro-Famili (24 Base Learners) + Bayes Prior-Shift Calibration"]
    S5 --> S6["Tahap 6: Strictly Nested In-Fold Meta-Stacking (3 Meta-Ensembles) + Multi-Regime Metrics"]
    S6 --> S7["Tahap 7: Simpan 7 Artefak .parquet di /kaggle/working (Zero CSV)"]
    S7 --> S8["Tahap 8: Pull Artefak via tools/kaggle_pull.ps1 ke modeling_script/output/"]
    S8 --> S9["Tahap 9: Post-Execution Evaluation Gates (G1-G8) & Update ledger/experiments.parquet"]
```

---

## 2. Daftar Perintah Eksekusi Standar (PowerShell)

1. **Pre-Flight Check & Verifikasi Kebijakan Zero-CSV:**
   ```powershell
   Get-ChildItem -Recurse -Filter "*.csv" | Measure-Object
   ```
   *(Wajib menghasilkan `Count = 0`.)*

2. **Push & Eksekusi Kaggle Private Kernel (NON-SUBMISSION):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools/kaggle_run.ps1 `
     -ScriptPath "modeling_script/20_exp017_imbalanced_svm_svr_multi_family_kaggle.R" `
     -KernelSlug "kaggle-auto-win-sta1581-exp017-imbal-svm-svr" `
     -Title "Kaggle Auto Win STA1581 EXP017 Imbalanced SVM SVR Multi-Family" `
     -EnableGpu true
   ```

3. **Monitor Status & Unduh Artefak `.parquet`:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools/kaggle_pull.ps1 `
     -KernelSlug "kaggle-auto-win-sta1581-exp017-imbal-svm-svr" `
     -OutDir "modeling_script/output"
   ```

4. **Larangan Mutlak (`Zero Autonomous Submission`):**
   - **TIDAK BOLEH** memanggil `tools/submit.ps1` atau `kaggle competitions submit`.

---

## 3. Skema Artefak Keluaran Wajib (100% Apache Parquet)

Seluruh keluaran disimpan di `/kaggle/working/` dan ditarik ke `modeling_script/output/`:

| No | Nama Berkas `.parquet` | Isi & Skema Kolom |
| :---: | :--- | :--- |
| 1 | `exp_017_model_benchmark.parquet` | 24 Base Models + 3 Nested Ensembles: `Model`, `Macro_Family`, `Imbalance_Method`, `OOF_AUC`, `Fold_AUC_SD`, `PR_AUC`, `Brier_Score`, `LogLoss`, `BA_NestedOpt`, `PosPct_NestedOpt`, `BA_Prior1867`, `BA_Vertex1334`, `BA_Valley1286`, `Delta_AUC_vs_LGBNat`, `Bootstrap_SE`, `Z_Score`, `Train_Sec` |
| 2 | `exp_017_imbalanced_ablation.parquet` | Ringkasan komparasi 6 strategi imbalanced pada backbone identik (Natural, Cost-Sensitive, SMOTE, Borderline-SMOTE, SMOTE-Tomek, EasyEnsemble) |
| 3 | `exp_017_svm_svr_tuning_log.parquet` | Rekam jejak tuning grid $(C, \gamma, \epsilon)$ untuk Linear SVM, Nystroem RBF-SVM, Exact Balanced RBF-SVC, Nystroem RBF-SVR, dan Exact Balanced RBF-SVR |
| 4 | `exp_017_diversity_correlation.parquet` | Matriks korelasi Spearman OOF antar seluruh makro-famili (bukti keragaman ortogonal) |
| 5 | `exp_017_meta_weights.parquet` | Bobot rata-rata 5-fold dari Nested Non-Negative Logit Stacker, Simplex Blend, dan Caruana Hill-Climbing |
| 6 | `oof_predictions_exp_017.parquet` | `ID`, `fold`, `Y_true`, plus seluruh probabilitas OOF terkalibrasi (45.000 baris) |
| 7 | `test_probabilities_exp_017.parquet` | `ID`, plus probabilitas test terkalibrasi dari seluruh makro-famili & 3 Nested Ensembles (5.000 baris — **TIDAK DISUBMIT**) |

---

## 4. Kerangka Evaluasi Pasca-Eksekusi (8 Automated Evaluation Gates)

Setelah artefak ditarik dari Kaggle Cloud, hasil akan dinilai secara objektif menggunakan **8 Gerbang Evaluasi**:

| Gate | Dimensi Evaluasi | Kriteria Lolos (Pass Threshold) |
| :---: | :--- | :--- |
| **G1** | **Audit Anti-Leakage & Fold Parity** | Fold hash exact = `feb32c5146ef34de`; `ID` absen dari fitur; OOF meta-ensemble dihitung 100% nested; nol nilai `NA`/`NaN`/inf pada OOF & test. |
| **G2** | **Verdict Penanganan Imbalanced Data** | Mengidentifikasi secara empiris apakah Cost-Sensitive / SMOTE / Borderline-SMOTE / SMOTE-Tomek / EasyEnsemble menaikkan OOF AUC, PR-AUC, atau Nested-CV BA dibanding Natural Prior ($\Delta > 2\,\text{SE}$). |
| **G3** | **Verdict Tuning SVM & SVR** | Tuned SVM & SVR pada RankGauss mengalahkan benchmark scratch awal (`0.675–0.752`) secara signifikan (target $\text{AUC} \ge 0.760$–$0.772$). |
| **G4** | **Audit Keragaman Lintas-Famili** | Minimal 3 makro-famili memiliki korelasi Spearman $r < 0.92$ terhadap GBDT terbaik dan memperoleh bobot positif ($w_m > 0$) di Nested Meta-Ensemble. |
| **G5** | **Audit Kalibrasi Probabilitas** | Pasca Bayes Prior-Shift Calibration, seluruh model memiliki rata-rata probabilitas prediksi $\bar{p} \in [0.16, 0.21]$ (selaras dengan $\pi = 0.1867$) dan Brier Score membaik di ensemble. |
| **G6** | **Nested-CV Balanced Accuracy Multi-Rezim** | Evaluasi lengkap pada 4 rezim: Nested-Optimal ($t^*$), Prior $18.67\%$, Vertex $13.34\%$, Valley $12.86\%$ — target Nested-Optimal BA $\ge 0.710$ dan OOF AUC jujur (non-leaked) $> 0.7775$. |
| **G7** | **Uji Generalisasi & Stabilitas Test** | Distribusi probabilitas test selaras dengan OOF (tidak ada pergeseran ekstrem KS-stat) dan Cohen's Kappa vs `EXP_010` / `EXP_014` tercatat. |
| **G8** | **Kepatuhan Repositori (Zero-CSV & Non-Submit)** | 0 file `.csv` di repositori, 0 kuota submission terpakai, seluruh hasil dicatat ke `ledger/experiments.parquet`. |
