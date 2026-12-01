# PRD Eksekusi Final v6.0 (Pure Python GPU/CPU Dual-Environment Runbook)
## Arsitektur Komputasi Cepat Lokal & Kaggle Cloud (`EXP_020` — TabPFN v2 + TabM + RealMLP + CatBoost/GBDT + SVM/SVR + Imbalanced Matrix — NON-SUBMISSION)

| Metadata | Spesifikasi |
| :--- | :--- |
| **Versi Dokumen** | **6.0 — Final Execution PRD (Python Native GPU & Multi-Core CPU)** |
| **Status** | **FINAL EXECUTION RUNBOOK — BELUM DIEKSEKUSI** *(Menunggu persetujuan eksplisit pengguna)* |
| **PRD Master** | [`PRD_v6_SOTA_LITERATURE_TABPFN_PYTHON_MASTER.md`](PRD_v6_SOTA_LITERATURE_TABPFN_PYTHON_MASTER.md) |
| **PRD Evaluasi** | [`PRD_v6_FINAL_EVALUATION_FRAMEWORK.md`](PRD_v6_FINAL_EVALUATION_FRAMEWORK.md) |
| **Lingkungan Target** | **Dual-Mode Native Python (`3.10–3.12`)**: (1) **Kaggle Cloud GPU P100/T4 + 4 vCPU** *(utama, full SOTA)* & (2) **Workstation Lokal Windows CPU/GPU** *(pengembangan, smoke-test, & evaluasi cepat)* |
| **Mode Submission** | **STRICTLY NON-SUBMISSION** (`0` kuota submission dipakai selama Fase R&D `EXP_020a`–`EXP_020c`) |
| **Format Data Wajib** | **100% Apache Parquet (`.parquet`) via `pyarrow` — ZERO CSV!** |

---

## 1. Mengapa Arsitektur Pure Python GPU/CPU + Modular 3-Stage Kernel?

Berdasarkan pengalaman eksekusi `EXP_014` & `EXP_017`, menggabungkan 35+ model ter-tuning (*TabPFN v2 + TabM + RealMLP + 6 CatBoost + Matriks Imbalanced Lengkap + Multi-Gamma SVM/SVR*) dalam **1 kernel tunggal** berisiko memakan waktu $> 60$ menit dan sulit di-debug bila satu pustaka gagal.

Oleh karena itu, **PRD Eksekusi Final v6.0** memecah eksekusi menjadi **3 Stage Modular Independen** yang seluruhnya berbagi **100% Bit-Exact Fold Split (`feb32c5146ef34de`)** dan bertukar data murni via **`.parquet`**:

```mermaid
flowchart TD
    Pre["PRE-FLIGHT & HARDWARE PROBE (Lokal / Cloud)<br/>Auto-Detect CUDA GPU vs Multi-Core CPU | Verifikasi 0 CSV | Verifikasi Fold SHA256"]

    Pre --> S1["STAGE 1 — EXP_020A (Kaggle GPU/CPU — ~15-20 mnt)<br/>Slug: sta1581-exp020a-fe6-imbal-catboost<br/>• FE v6 (60+ fitur) + 4-Gate Nested FS (4 Family Views)<br/>• Showdown Data-Level (ROS/RUS/SMOTE/SMOTE-NC/ADASYN/Border/Tomek/ENN)<br/>  vs Model-Level (SPW+max_delta_step/Penalty/Focal/EffNum/EasyEns/Cascade)<br/>• 6 Variasi CatBoost Tuned (Optuna TPE) + Top-K Pool (T+E)<br/>• XGBoost & LightGBM Tuned + Top-K Pool (T+E)"]

    Pre --> S2["STAGE 2 — EXP_020B (Kaggle GPU P100/T4 — ~15-22 mnt)<br/>Slug: sta1581-exp020b-tabpfn-tabm-realmlp<br/>• TabPFN v2 Tuned Suite (Stratified Bagging 10k, Balanced 1:1 EasyEns,<br/>  Temperature & balance_probabilities Tuning + Optional Fine-Tuning)<br/>• TabM (ICLR 2025 BatchEnsemble + PLE, Optuna GPU)<br/>• RealMLP (NeurIPS 2024 pytabkit, Optuna GPU)<br/>• Upgraded Multi-Gamma Nystroem SVM & SVR + Exact Bagged RBF-SVC/SVR<br/>• Tuned Spline-GAM, KernelRidge, Multi-Scale KNN, ElasticNet, LDA, Platt QDA/GNB"]

    S1 & S2 --> S3["STAGE 3 — EXP_020C (Lokal atau Kaggle CPU — ~3-5 mnt)<br/>• Gabungkan seluruh OOF & Test Parquet (EXP_020A + EXP_020B + EXP_017)<br/>• Strictly Nested TabArena T+E Meta-Ensembling (Logit Stack, Simplex, Caruana Rank)<br/>• CalArena Multi-Calibrator Audit (Bayes-Shift vs Temperature vs Beta vs Segmented)<br/>• 14-Gate Evaluation Suite (E1-E14) + 2000x Monte-Carlo 30%/70% Private Simulation"]

    S3 --> Bridge["R ACADEMIC BRIDGE (Kepatuhan STA1581 IPB)<br/>Skrip R membaca artefak .parquet -> Audit Gatekeeper + Kompilasi .Rmd -> .html & PDF"]
```

---

## 2. Desain Modular Python Portabel (Lokal & Kaggle Cloud)

### 2.1 Struktur Direktori Python (`python_pipeline/` — 100% Bebas CSV)
```text
python_pipeline/
├── config_exp020.yaml                  # Spesifikasi global eksperimen & ruang tuning Optuna
├── core_utils.py                       # Auto GPU/CPU detector, Bit-Exact Fold loader (feb32c5146ef34de),
│                                       # Parquet I/O (pyarrow), Bayes Prior-Shift, Beta/Temp/Platt Calibrators
├── fe_and_selection.py                 # FE v6 (F0-F7 strictly in-fold) + 4-Gate Nested FS (4 Family Views)
├── imbalanced_engine.py                # Pure NumPy+BLAS Resamplers (ROS, RUS, SMOTE, SMOTE-NC Stratum-Lock,
│                                       # Borderline-SMOTE, ADASYN, Tomek, ENN, EasyEnsemble, BalanceCascade)
├── stage1_exp020a_imbal_gbdt_cb.py     # Stage 1: Imbalanced Showdown + 6 CatBoost + XGB/LGB Optuna (T+E)
├── stage2_exp020b_tabpfn_dl_kernel.py  # Stage 2: TabPFN v2 + TabM + RealMLP + Tuned SVM/SVR/NonParam/Param
└── stage3_exp020c_te_fusion_eval.py    # Stage 3: Nested T+E Super-Ensemble + CalArena + 14-Gate Evaluator
```

### 2.2 Protokol Deteksi Perangkat Keras Otomatis (`HardwareProfile`)
Skrip otomatis menyesuaikan diri tanpa mengubah satu baris kode pun antara **Lokal (Windows CPU/GPU)** dan **Kaggle Cloud (Linux CUDA T4/P100)**:
- **Deteksi Otomatis:** `torch.cuda.is_available()`, VRAM GPU (`torch.cuda.get_device_properties(0).total_memory`), jumlah inti CPU (`os.cpu_count()`), serta keberadaan direktori `/kaggle/input`.
- **Mode CLI Fleksibel:**
  - `--mode smoke`: Subset stratified 3.000 baris, 3 Optuna trials/model (~60–90 detik di lokal untuk verifikasi *zero-bug* sebelum push!).
  - `--mode local-cpu`: Skala lokal optimal (n_jobs=-1, TabPFN memakai subsample ringan/dilewati ke Cloud GPU, GBDT/SVM/SVR/Spline/Parametric berjalan penuh di CPU).
  - `--mode kaggle-gpu`: Mode penuh SOTA di Kaggle Cloud P100/T4 GPU (TabPFN v2 GPU + TabM GPU + RealMLP GPU + CatBoost GPU/CPU + XGBoost CUDA `hist` + Optuna 25–60 trials + `T+E` Top-3 pool!).

### 2.3 Protokol Instalasi & Pengaman Khusus **TabPFN v2**, **TabM**, & **RealMLP** di Kaggle Cloud
1. **Dependensi Cloud (dengan `enableInternet = true` di Kaggle Kernel):**
   ```bash
   pip install -q --no-cache-dir tabpfn tabpfn-extensions tabm pytabkit optuna
   ```
2. **Pengaman Checkpoint TabPFN v2 / v2.5 (Anti-Gated-HF Crash!):**
   - **Lapis 1:** Mencoba memuat `TabPFNClassifier` v2 open weights (`ModelVersion.V2` / `tabpfn-v2-classifier.ckpt`) yang dapat diunduh otomatis tanpa token gated.
   - **Lapis 2:** Jika `HF_TOKEN` tersedia via Kaggle Secrets (JANGAN pernah di-hardcode di repositori!), mengaktifkan checkpoint **TabPFN-2.5** (kapasitas konteks hingga 50.000 baris).
   - **Lapis 3 (*Graceful Memory Guard*):** Menjalankan `torch.cuda.empty_cache()` setelah setiap bag/fold; konteks TabPFN dipatok aman di `max_context = 8.000–10.000` baris per bag pada GPU 16 GB (sehingga peak VRAM terjaga $< 10$ GB — **0% risiko CUDA OOM**!).
   - **Lapis 4 (*Zero-Crash Fallback*):** Jika instalasi atau download bobot TabPFN diblokir jaringan, modul mencatat status `[SKIPPED-NET]` di log tanpa menghentikan eksekusi `TabM`, `RealMLP`, `SVM/SVR`, dan lainnya.

### 2.4 Pengaman Komputasi Cepat (*Anti-Bottleneck Guardrails*)
- **XGBoost:** `tree_method="hist"`, otomatis `"device": "cuda"` pada GPU (`xgboost >= 2.0`), CPU multi-thread di lokal.
- **CatBoost:** `Ordered` + `SymmetricTree`/`Lossguide` di CPU 4-core atau GPU (catatan penting literatur CatBoost: **`Lossguide` & `MVS` dan `rsm` di CatBoost paling stabil & lengkap fiturnya di CPU `thread_count=-1`**, sedangkan `SymmetricTree` / `Bayesian` sangat cepat di GPU `task_type="GPU"` — `stage1` memilih `GPU` vs `CPU` secara cerdas per variasi CatBoost!).
- **Nystroem Multi-Gamma SVR/SVM:** WAJIB primal Trust-Region Newton (`dual=False`, `squared_epsilon_insensitive` untuk Nystroem SVR; Exact L1 `SVR` via parallel balanced bags `joblib.Parallel(n_jobs=-1)`).
- **Semua Resampler (`SMOTE`, `SMOTE-NC`, `Borderline`, `ADASYN`, `Tomek`, `ENN`) & `KNN`:** Pure NumPy + `NearestNeighbors(algorithm="brute", n_jobs=-1)` (OpenBLAS GEMM, bebas *version conflict* `imblearn`).
- **Optuna Pruning:** Menggunakan `TPESampler(seed=1581)` + `MedianPruner(n_startup_trials=8)` + `timeout` batas waktu keras per studi agar runtime Stage 1 & Stage 2 masing-masing terjamin **$\le 22$ menit**!

---

## 3. Runner Kaggle Cloud Python Native (`tools/kaggle_run_py.ps1` — Rencana Baru)

Saat ini `tools/kaggle_run.ps1` membungkus skrip `.R` ke dalam launcher Python. Untuk PRD v6.0, kita menambahkan pendamping ramping **`tools/kaggle_run_py.ps1`** (tetap **Private Kernel, NON-SUBMISSION, 100% Parquet Output, Zero Credential Leakage**) yang mengunggah skrip Python langsung (`language = "python"`) ke Kaggle Cloud sehingga **menghemat ~2–3 menit waktu bootstrap instalasi R** di setiap eksekusi cloud!

### Contoh Perintah Eksekusi (Hanya Dijalankan Setelah Persetujuan Anda)
```powershell
# 1. Smoke test lokal cepat (< 90 detik) — verifikasi zero-bug & zero-CSV
python python_pipeline/stage1_exp020a_imbal_gbdt_cb.py --mode smoke

# 2. Push & Jalankan Stage 1 (EXP_020A: FE v6 + Imbalanced Showdown + 6 CatBoost Optuna)
powershell -ExecutionPolicy Bypass -File tools/kaggle_run_py.ps1 `
  -ScriptPath "python_pipeline/stage1_exp020a_imbal_gbdt_cb.py" `
  -KernelSlug "sta1581-exp020a-fe6-imbal-catboost" `
  -Title "STA1581 EXP020A FE6 Imbal CatBoost SOTA" `
  -EnableGpu true

# 3. Push & Jalankan Stage 2 (EXP_020B: TabPFN v2 + TabM + RealMLP + Tuned SVM/SVR)
powershell -ExecutionPolicy Bypass -File tools/kaggle_run_py.ps1 `
  -ScriptPath "python_pipeline/stage2_exp020b_tabpfn_dl_kernel.py" `
  -KernelSlug "sta1581-exp020b-tabpfn-tabm-realmlp" `
  -Title "STA1581 EXP020B TabPFN TabM RealMLP SVR" `
  -EnableGpu true

# 4. Pull seluruh artefak .parquet dari Stage 1 & Stage 2 (NON-SUBMISSION)
powershell -ExecutionPolicy Bypass -File tools/kaggle_pull.ps1 -KernelSlug "sta1581-exp020a-fe6-imbal-catboost" -OutDir "modeling_script/output"
powershell -ExecutionPolicy Bypass -File tools/kaggle_pull.ps1 -KernelSlug "sta1581-exp020b-tabpfn-tabm-realmlp" -OutDir "modeling_script/output"

# 5. Jalankan Stage 3 (Nested T+E Fusion + CalArena + 14-Gate Evaluation) di Lokal!
python python_pipeline/stage3_exp020c_te_fusion_eval.py
```

---

## 4. Kontrak Keluaran Artefak Resmi (9 Berkas 100% Apache Parquet)

| Stage | Nama Berkas `.parquet` (di `modeling_script/output/`) | Isi |
| :---: | :--- | :--- |
| **Stage 1** | `exp_020a_fe6_selection_audit.parquet` | Skor 4-Gate Nested FS + penugasan ke 4 *Family Views* |
| **Stage 1** | `exp_020a_imbalanced_showdown.parquet` | Matriks head-to-head Data-Level (`ROS`, `RUS`, `SMOTE`, `SMOTE-NC`, `ADASYN`, `Borderline`, `Tomek`, `ENN`) vs Model-Level (`SPW+max_delta_step`, `Penalty`, `SqrtBalanced`, `Focal`, `EffNum`, `EasyEns`, `BalanceCascade`, `Hybrid`) |
| **Stage 1** | `oof_exp_020a_gbdt_cb_te.parquet` & `test_exp_020a_gbdt_cb_te.parquet` | OOF (45k) & Test (5k) seluruh model + **Top-3 `T+E` configs** CatBoost/XGB/LGB |
| **Stage 2** | `exp_020b_tabpfn_dl_kernel_tuning.parquet` | Log tuning lengkap **TabPFN v2**, **TabM**, **RealMLP**, **Multi-Gamma SVM/SVR**, **Spline-GAM**, **KNN**, **Parametric** |
| **Stage 2** | `oof_exp_020b_tabpfn_dl_kernel.parquet` & `test_exp_020b_tabpfn_dl_kernel.parquet` | OOF (45k) & Test (5k) seluruh model Stage 2 + **`T+E` pools** |
| **Stage 3** | `exp_020c_master_14gate_benchmark.parquet` | Benchmark final seluruh model (`T` vs `T+E`), CalArena comparison, 500× Bootstrap $Z$, & 5-regime BA |
| **Stage 3** | `exp_020c_private70_montecarlo_risk.parquet` | Hasil simulasi 2.000× split 30%/70% (`VaR 5%`, `P(Win_Private)`, Shake-Down risk) & Teacher-Sim Minimax BA |
| **Stage 3** | `oof_predictions_exp_020_final.parquet` & `test_probabilities_exp_020_final.parquet` | Probabilitas akhir terkalibrasi dari seluruh Super-Ensemble (`0` submission otomatis!) |

---

## 5. Protokol Kepatuhan Akademis (`STA1581`) & Zero-Submission

1. **Zero Autonomous Submission:** Seluruh Stage 1–3 beroperasi **100% NON-SUBMISSION** (`0` kuota terpakai). Kandidat submission hanya disiapkan dan dikirim setelah Anda menyetujui proposal eksplisit (nama file `.parquet`, SHA-256, proporsi positif, risiko).
2. **Zero CSV Policy:** Baik skrip Python maupun R dilarang keras menulis `.csv` atau `.txt` tabular ke disk repositori.
3. **Kepatuhan RMarkdown `STA1581`:** Skrip R evaluator (`modeling_script/23_exp020_r_audit_and_report.R`) membaca langsung seluruh `.parquet` dari Stage 1–3 untuk menghasilkan tabel, grafik, dan laporan `.Rmd -> .html` + `.pdf` resmi kuliah.
