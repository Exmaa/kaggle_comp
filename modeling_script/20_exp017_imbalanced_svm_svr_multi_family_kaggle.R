# ==============================================================================
# 20_exp017_imbalanced_svm_svr_multi_family_kaggle.R — EXP_017
# Multi-Paradigm Imbalanced Ensemble (Non-Linear + Tuned SVM & SVR +
# Non-Parametric + Parametric + Deep Neural) — KAGGLE CLOUD NON-SUBMISSION
# Proyek    : KAGGLE_AUTO_WIN (Praktikum Sains Data STA1581 — pecutAI)
# Referensi : workflow/PRD_v4_PRE_EXECUTION_MULTI_PARADIGM_IMBALANCED.md
#             workflow/PRD_v4_EXECUTION_AND_EVALUATION_RUNBOOK.md
# Aturan    : 100% Bahasa R | 100% Apache Parquet (.parquet) | ZERO CSV
#             ZERO LEAKAGE | BIT-EXACT CV FOLDS (feb32c5146ef34de) | ZERO SUBMIT
# ==============================================================================

t_start <- Sys.time()
cat("################################################################################\n")
cat("# EXP_017: MULTI-PARADIGM IMBALANCED ENSEMBLE (SVM + SVR + NON-PARAM + PARAM)  #\n")
cat("# MODE: KAGGLE CLOUD R&D SANDBOX — STRICTLY NON-SUBMISSION (100% PARQUET)      #\n")
cat("################################################################################\n\n")

args_cli   <- commandArgs(trailingOnly = TRUE)
SMOKE_TEST <- "--smoke-test" %in% args_cli
options(timeout = 15)

find_py_exe <- function() {
  cands <- unique(c(
    Sys.getenv("KAGGLE_PY_EXE", unset = ""),
    Sys.getenv("RETICULATE_PYTHON", unset = ""),
    "/opt/conda/bin/python",
    "/usr/bin/python3",
    "C:/Users/eman/AppData/Local/Programs/Python/Python312/python.exe",
    unname(Sys.which("python")),
    unname(Sys.which("python3"))
  ))
  cands <- cands[nzchar(cands) & file.exists(cands)]
  cands <- cands[!grepl("WindowsApps", cands, ignore.case = TRUE)]
  for (pc in cands) {
    rc <- suppressWarnings(system2(pc, args = c("-c", "import numpy, sklearn, lightgbm, xgboost, catboost"), stdout = FALSE, stderr = FALSE))
    if (identical(rc, 0L)) return(pc)
  }
  for (pc in cands) {
    rc <- suppressWarnings(system2(pc, args = c("-c", "import numpy, pyarrow"), stdout = FALSE, stderr = FALSE))
    if (identical(rc, 0L)) return(pc)
  }
  if (length(cands) > 0L) cands[1L] else ""
}
PY_EXE <- find_py_exe()
cat(sprintf("[ENV] Python bridge: %s\n", ifelse(nzchar(PY_EXE), PY_EXE, "<none>")))

ensure_r_pkg <- function(pkg, optional = TRUE) {
  if (requireNamespace(pkg, quietly = TRUE)) return(TRUE)
  has_net <- identical(Sys.getenv("KAGGLE_HAS_INTERNET"), "1")
  if (!has_net) return(FALSE)
  tryCatch({
    install.packages(pkg, quiet = TRUE)
    requireNamespace(pkg, quietly = TRUE)
  }, error = function(e) {
    if (!optional) stop(e)
    FALSE
  })
}

if (!requireNamespace("data.table", quietly = TRUE)) ensure_r_pkg("data.table", optional = FALSE)
if (!requireNamespace("jsonlite", quietly = TRUE))   ensure_r_pkg("jsonlite",   optional = FALSE)

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
})

HAS_NANOPARQUET <- tryCatch({
  requireNamespace("nanoparquet", quietly = TRUE) && is.function(nanoparquet::read_parquet)
}, error = function(e) FALSE)

# ------------------------------------------------------------------------------
# Parquet I/O Handlers (100% Parquet-Only, PyArrow Safe Fallback)
# ------------------------------------------------------------------------------
write_pq_via_pyarrow <- function(dt, path) {
  if (!nzchar(PY_EXE)) stop("PyArrow/nanoparquet tidak tersedia.")
  tmp_dir <- tempfile("pq_w_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  cols_meta <- list()
  col_names <- names(dt)
  for (i in seq_along(col_names)) {
    cn <- col_names[i]
    v  <- dt[[cn]]
    fn <- sprintf("col_%03d", i)
    if (is.integer(v)) {
      p <- file.path(tmp_dir, paste0(fn, ".bin"))
      writeBin(as.integer(v), p, size = 4L, endian = "little")
      cols_meta[[i]] <- list(name = cn, dtype = "int32", file = p)
    } else if (is.numeric(v) || is.logical(v)) {
      p <- file.path(tmp_dir, paste0(fn, ".bin"))
      writeBin(as.double(v), p, size = 8L, endian = "little")
      cols_meta[[i]] <- list(name = cn, dtype = "float64", file = p)
    } else {
      p <- file.path(tmp_dir, paste0(fn, ".json"))
      jsonlite::write_json(as.list(as.character(v)), p, auto_unbox = TRUE)
      cols_meta[[i]] <- list(name = cn, dtype = "string", file = p)
    }
  }
  meta_path <- file.path(tmp_dir, "schema.json")
  py_path   <- file.path(tmp_dir, "write_pq.py")
  jsonlite::write_json(list(n = nrow(dt), out = normalizePath(path, mustWork = FALSE), cols = cols_meta),
                       meta_path, auto_unbox = TRUE)
  writeLines(c(
    "import json, sys, numpy as np, pyarrow as pa, pyarrow.parquet as pq",
    "with open(sys.argv[1], 'r', encoding='utf-8') as f: meta = json.load(f)",
    "arrays, names = [], []",
    "for c in meta['cols']:",
    "    names.append(c['name'])",
    "    if c['dtype'] == 'int32': arrays.append(pa.array(np.fromfile(c['file'], dtype='<i4')))",
    "    elif c['dtype'] == 'float64': arrays.append(pa.array(np.fromfile(c['file'], dtype='<f8')))",
    "    else:",
    "        with open(c['file'], 'r', encoding='utf-8') as sf: arrays.append(pa.array(json.load(sf)))",
    "pq.write_table(pa.table(arrays, names=names), meta['out'], compression='snappy')"
  ), py_path)
  rc <- system2(PY_EXE, args = c(py_path, meta_path))
  if (!identical(rc, 0L) || !file.exists(path)) stop("Gagal menulis Parquet via PyArrow!")
}

read_pq_via_pyarrow <- function(path) {
  if (!nzchar(PY_EXE)) stop("PyArrow/nanoparquet tidak tersedia.")
  tmp_dir <- tempfile("pq_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)
  py_path   <- file.path(tmp_dir, "read_pq.py")
  meta_path <- file.path(tmp_dir, "schema.json")
  writeLines(c(
    "import json, os, sys, numpy as np, pyarrow as pa, pyarrow.parquet as pq",
    "tbl = pq.read_table(sys.argv[1])",
    "out_dir = sys.argv[2]",
    "meta = {'n': tbl.num_rows, 'cols': []}",
    "for i, name in enumerate(tbl.column_names):",
    "    col = tbl.column(i)",
    "    t = col.type",
    "    fn = f'col_{i:03d}'",
    "    if pa.types.is_integer(t) or pa.types.is_boolean(t):",
    "        col.to_numpy().astype('<i4').tofile(os.path.join(out_dir, fn + '.bin'))",
    "        meta['cols'].append({'name': name, 'dtype': 'int32', 'file': os.path.join(out_dir, fn + '.bin')})",
    "    elif pa.types.is_floating(t):",
    "        col.to_numpy().astype('<f8').tofile(os.path.join(out_dir, fn + '.bin'))",
    "        meta['cols'].append({'name': name, 'dtype': 'float64', 'file': os.path.join(out_dir, fn + '.bin')})",
    "    else:",
    "        with open(os.path.join(out_dir, fn + '.json'), 'w', encoding='utf-8') as sf: json.dump([str(x) for x in col.to_pylist()], sf)",
    "        meta['cols'].append({'name': name, 'dtype': 'string', 'file': os.path.join(out_dir, fn + '.json')})",
    "with open(sys.argv[3], 'w', encoding='utf-8') as mf: json.dump(meta, mf)"
  ), py_path)
  rc <- system2(PY_EXE, args = c(py_path, normalizePath(path, mustWork = TRUE), tmp_dir, meta_path))
  if (!identical(rc, 0L)) stop("Gagal membaca Parquet via PyArrow!")
  meta <- jsonlite::fromJSON(meta_path, simplifyVector = FALSE)
  n_rows <- meta$n
  cols_list <- vector("list", length(meta$cols))
  names(cols_list) <- sapply(meta$cols, function(x) x$name)
  for (cmeta in meta$cols) {
    if (cmeta$dtype == "int32") cols_list[[cmeta$name]] <- readBin(cmeta$file, what = "integer", n = n_rows, size = 4L, endian = "little")
    else if (cmeta$dtype == "float64") cols_list[[cmeta$name]] <- readBin(cmeta$file, what = "numeric", n = n_rows, size = 8L, endian = "little")
    else cols_list[[cmeta$name]] <- unlist(jsonlite::fromJSON(cmeta$file))
  }
  as.data.table(cols_list)
}

read_pq <- function(path) {
  if (HAS_NANOPARQUET) {
    res <- tryCatch(as.data.table(nanoparquet::read_parquet(path)), error = function(e) NULL)
    if (!is.null(res)) return(res)
  }
  read_pq_via_pyarrow(path)
}

write_pq <- function(dt, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  if (HAS_NANOPARQUET) {
    ok <- tryCatch({ nanoparquet::write_parquet(as.data.frame(dt), path); TRUE }, error = function(e) FALSE)
    if (ok) return(invisible(TRUE))
  }
  write_pq_via_pyarrow(dt, path)
}

# ------------------------------------------------------------------------------
# Exact Bit-Identical Embedded CV Folds from data/cv_folds.parquet (Seed=1581)
# SHA-256 Prefix: feb32c5146ef34de (Fixes PRD v3 C2 Fold Drift!)
# ------------------------------------------------------------------------------
FOLDS_ZLIB_B64 <- gsub("\\s+", "", r"---(eNpNnQmiHLeOBM9EgLj/1dTMCNSTx/NtS3rdVVywJBKJnrpnTvXpuTXd9/fPM9XT5/1dNXXu/P71dNf7Z3X176859/3Ird/f/fvV
8376vj/xPjB/vx+rqvv77Pv72fdR8/uX3y/c8/7g7z/P79/r9/2/L/r9s95//H7q95t1fl9z732P9z7s/TXnPeLvx+v8fu5MvuP3
YDP3fdHvS97HvSd8Xznv8/r6e++v91vzfrPfZ75nuZXHmvm93Pn9lW/9fXrna37f8vvx+56+33f8fui95W+13uu+3/x9Uv1+PV+Q
H37/3vy53y/+Puj3Pee93+9P5oN+//e+7vd7v+/9/evvHd5C13vRtxG/H38P/vuavPdbsd+fzMe/33qbk1V7T1lZ1bz0b9XOW8c8
9bimb29+K/b7rN+v37w3C/F7h+zbW+bT2d230m+f7lu991j9fuG9XueZ31O9Zajs3W/dKmv1W+Y52ZLfQ70teF/z++d7rvfH3p69
B8tnv+f4vfPNaeu8+FvKd5Tyk+PWveV4u/1W6r6tPCdflx2vyka817vZns5SzlvzdzLnnZp+2/j2MOfy5DzUO82/H3vf9xb5/fI7
05WtectdWYm3VNlxPuQt7Dsk78+/x34/+3bw93Tvrd8L5nXejmbbL3sw7zq8s/yu0Xnr+r5vOID3nfO3O28Tf5/wLkAe/F2oeQfl
rd/bjsoq5ZVYj1zId5B/n9s5j+/UvJPxe693Fpprl+OR18nvnNzUezgE74+87Xq38+YEVWXL3q5cDlue8a1Jbk7leP3+mTd87125
tOfkM9/nvRfNHc2ty+2Yt6Tv0Fbe8d2w92nvPr9NPzn2by/eCT25R2+FKkf+/e97lsY2/N49RumdO9foHbBzOFbFTX3r8GzI+4m3
9D1Zyn67kctbOSzvKlWsVj7i3dy3je+T3l7GeuQI5yEmv5JHeduWNfh97Hv09/Rvv9/m/76Dp3qbPe9mXMxNvu0ZgfdTuaRvsZ6B
ewfjHfH38RXr2TnS77H7HaL3j3fjcl7ep+XqTTbkZkcmzzk8afGlz25fn4Bnfselsl3vPlVzJvPzbN7JCucg5ldynd5a5+7HQAx2
qg7m7J3bwqRlY3K8WK3L3YtpwvS8/37HIq+YK3jeSZnnQ95Zy/ewKV6JHN5cyyrs/snNfCv4NvWdw/dKbwcLi9z5tZjQ3NkbF/We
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)---")

decode_exact_folds <- function(n_expected = 45000L) {
  tmp_d <- tempfile("folds_dec_")
  dir.create(tmp_d, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_d, recursive = TRUE, force = TRUE), add = TRUE)
  b64_f <- file.path(tmp_d, "f.b64")
  bin_f <- file.path(tmp_d, "f.bin")
  py_f  <- file.path(tmp_d, "dec.py")
  writeLines(FOLDS_ZLIB_B64, b64_f)
  writeLines(c(
    "import base64, hashlib, sys, zlib, numpy as np",
    "b64 = open(sys.argv[1], 'r').read().strip()",
    "raw = zlib.decompress(base64.b64decode(b64))",
    "h16 = hashlib.sha256(raw).hexdigest()[:16]",
    "assert h16 == 'feb32c5146ef34de', f'Fold hash mismatch: {h16}'",
    "arr = np.fromiter((int(chr(c)) for c in raw), dtype='<i4')",
    "arr.tofile(sys.argv[2])",
    "print(f'[FOLD-VERIFY PASS] N={len(arr)} | SHA256={h16}', flush=True)"
  ), py_f)
  rc <- system2(PY_EXE, args = c(py_f, b64_f, bin_f))
  if (!identical(rc, 0L)) stop("Gagal mendekode exact CV folds!")
  readBin(bin_f, what = "integer", n = n_expected, size = 4L, endian = "little")
}

# ------------------------------------------------------------------------------
# 1. Data Loading & Curated 30-Feature Engineering (Drop ID!)
# ------------------------------------------------------------------------------
build_curated_30_features <- function(dt, med_arpu_ref = NULL, med_rec_ref = NULL) {
  d <- copy(dt)
  d[, total_arpu := as.numeric(X2) + as.numeric(X6) + as.numeric(X9)]
  if (is.null(med_arpu_ref)) med_arpu_ref <- median(d$total_arpu)
  if (is.null(med_rec_ref))  med_rec_ref  <- median(d$X10)

  d[, data_rev_per_recharge  := as.numeric(X9) / (as.numeric(X10) + 0.1)]
  d[, voice_rev_per_recharge := as.numeric(X2) / (as.numeric(X10) + 0.1)]
  d[, recharge_per_region    := as.numeric(X10) / (as.numeric(X11) + 0.1)]
  d[, share_rev_voice        := as.numeric(X2) / (total_arpu + 1.0)]
  d[, share_rev_sms          := as.numeric(X6) / (total_arpu + 1.0)]
  d[, avg_call_duration      := as.numeric(X1) / (as.numeric(X3) + 0.1)]
  d[, rev_per_call_min       := as.numeric(X2) / (as.numeric(X1) + 0.1)]
  d[, rev_per_call_freq      := as.numeric(X2) / (as.numeric(X3) + 0.1)]
  d[, rev_per_mb             := as.numeric(X9) / (as.numeric(X8) + 0.1)]
  d[, offnet_call_mins       := as.numeric(X1) * (1.0 - pmin(1.0, pmax(0, as.numeric(X5))))]
  d[, offnet_sms_rev         := as.numeric(X6) * (1.0 - pmin(1.0, pmax(0, as.numeric(X7))))]
  d[, is_zero_data           := as.integer(X8 == 0)]
  d[, cross_operator_rev     := (1.0 - pmin(1.0, pmax(0, as.numeric(X5)))) * (1.0 - pmin(1.0, pmax(0, as.numeric(X7)))) * total_arpu]
  d[, flag_vip_banking       := as.integer(total_arpu >= 40000 & (total_arpu / (as.numeric(X10) + 0.1)) >= 15000 & X11 >= 2)]
  d[, arpu_per_call_minute   := total_arpu / (as.numeric(X1) + 0.1)]
  d[, monetary_polarity      := (pmax(0, total_arpu)^1.5) / (pmax(0, as.numeric(X10)) + 0.1)]
  d[, seg_atm_profile        := as.integer(total_arpu >= med_arpu_ref & X10 <= med_rec_ref)]
  d[, seg_kiosk_profile      := as.integer(total_arpu < med_arpu_ref & X10 > med_rec_ref)]

  list(dt = d, med_arpu = med_arpu_ref, med_rec = med_rec_ref)
}

load_data <- function() {
  raw_tr_pq <- "data/training_data_tugas_praktikum_DataScience.parquet"
  raw_te_pq <- "data/testing_data_tugas_praktikum_DataScience.parquet"
  if (file.exists(raw_tr_pq) && file.exists(raw_te_pq)) {
    tr <- read_pq(raw_tr_pq)
    ts <- read_pq(raw_te_pq)
  } else if (dir.exists("/kaggle/input")) {
    all_in <- list.files("/kaggle/input", recursive = TRUE, full.names = TRUE)
    tr_f <- all_in[grepl("training_data", basename(all_in), ignore.case = TRUE)][1]
    te_f <- all_in[grepl("testing_data",  basename(all_in), ignore.case = TRUE)][1]
    if (is.na(tr_f) || is.na(te_f)) stop("Dataset tidak ditemukan di /kaggle/input!")
    read_any <- function(f) {
      if (grepl("\\.parquet$", f, ignore.case = TRUE)) read_pq(f) else data.table::fread(f, data.table = TRUE)
    }
    tr <- read_any(tr_f)
    ts <- read_any(te_f)
  } else {
    stop("Dataset training/testing tidak ditemukan!")
  }
  setorder(tr, ID)
  setorder(ts, ID)

  if (file.exists("data/cv_folds.parquet")) {
    f_dt <- read_pq("data/cv_folds.parquet")
    setorder(f_dt, ID)
    tr[, fold := as.integer(f_dt$fold)]
    cat("[FOLD-SOURCE] Loaded directly from local data/cv_folds.parquet (seed=1581)\n")
  } else {
    tr[, fold := decode_exact_folds(nrow(tr))]
    cat("[FOLD-SOURCE] Decoded bit-exact embedded cv_folds (seed=1581, sha256=feb32c5146ef34de)\n")
  }
  list(train = tr, test = ts)
}

cat("[1/4] Memuat dataset kompetisi & memverifikasi fold CV bit-identik...\n")
raw_data <- load_data()
tr_raw   <- raw_data$train
ts_raw   <- raw_data$test

if (SMOKE_TEST) {
  cat("[SMOKE-TEST] Mengambil subset stratified 3.000 baris latih & 500 baris uji...\n")
  set.seed(1581)
  idx_s0 <- sample(which(tr_raw$Y == 0), 2440)
  idx_s1 <- sample(which(tr_raw$Y == 1), 560)
  tr_raw <- tr_raw[sort(c(idx_s0, idx_s1))]
  ts_raw <- ts_raw[1:500]
}

cat(sprintf("   - Data Latih: %d baris (Prior Y=1: %.3f%%)\n", nrow(tr_raw), mean(tr_raw$Y) * 100))
cat(sprintf("   - Data Uji  : %d baris\n", nrow(ts_raw)))

cat("\n[2/4] Rekayasa 30 Fitur Terkurasi (ID wajib dihapus)...\n")
fe_tr_res <- build_curated_30_features(tr_raw)
train_dt  <- fe_tr_res$dt
fe_ts_res <- build_curated_30_features(ts_raw, med_arpu_ref = fe_tr_res$med_arpu, med_rec_ref = fe_tr_res$med_rec)
test_dt   <- fe_ts_res$dt

feature_cols <- setdiff(colnames(train_dt), c("ID", "Y", "fold"))
stopifnot(!("ID" %in% feature_cols))
stopifnot(length(feature_cols) == 30L)
cat(sprintf("   - Total Fitur Terkurasi: %d fitur (ID verified absent)\n", length(feature_cols)))

tmp_dir <- tempfile("exp017_bin_")
dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

y_tr <- as.integer(train_dt$Y)
f_tr <- as.integer(train_dt$fold)
writeBin(y_tr, file.path(tmp_dir, "y_train.bin"), size = 4L, endian = "little")
writeBin(f_tr, file.path(tmp_dir, "fold_train.bin"), size = 4L, endian = "little")

X_tr_mat <- as.matrix(train_dt[, ..feature_cols])
X_ts_mat <- as.matrix(test_dt[, ..feature_cols])
storage.mode(X_tr_mat) <- "double"
storage.mode(X_ts_mat) <- "double"
writeBin(as.double(t(X_tr_mat)), file.path(tmp_dir, "X_train.bin"), size = 8L, endian = "little")
writeBin(as.double(t(X_ts_mat)), file.path(tmp_dir, "X_test.bin"),  size = 8L, endian = "little")

meta_payload <- list(
  n_train  = nrow(X_tr_mat),
  n_test   = nrow(X_ts_mat),
  n_feat   = ncol(X_tr_mat),
  features = feature_cols,
  n_folds  = length(unique(f_tr)),
  smoke    = SMOKE_TEST
)
jsonlite::write_json(meta_payload, file.path(tmp_dir, "meta.json"), auto_unbox = TRUE)

cat("\n[3/4] Menjalankan Multi-Paradigm Imbalanced + SVM + SVR + Stacking Engine...\n")
py_engine_code <- r"-----(
import base64, hashlib, json, os, sys, time, warnings, zlib
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr
from sklearn.preprocessing import QuantileTransformer, StandardScaler, SplineTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC, LinearSVR, SVR
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from joblib import Parallel, delayed

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

HAS_TORCH = False
HAS_CUDA = False
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    HAS_TORCH = True
    HAS_CUDA = bool(torch.cuda.is_available())
except Exception:
    pass

t_engine_start = time.time()
work_dir = sys.argv[1]
with open(os.path.join(work_dir, "meta.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)

n_tr = int(meta["n_train"])
n_te = int(meta["n_test"])
n_ft = int(meta["n_feat"])
n_folds = int(meta["n_folds"])
smoke = bool(meta["smoke"])
feat_names = list(meta["features"])
assert "ID" not in feat_names, "LEAKAGE ERROR: ID found in feature list!"

y = np.fromfile(os.path.join(work_dir, "y_train.bin"), dtype="<i4")
folds = np.fromfile(os.path.join(work_dir, "fold_train.bin"), dtype="<i4")
X_tr = np.fromfile(os.path.join(work_dir, "X_train.bin"), dtype="<f8").reshape(n_tr, n_ft)
X_te = np.fromfile(os.path.join(work_dir, "X_test.bin"), dtype="<f8").reshape(n_te, n_ft)

X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

pi_true = float(np.mean(y == 1))
pos_weight_exact = float(np.sum(y == 0) / max(1, np.sum(y == 1)))
print(f"[PY-ENGINE] Train={n_tr}x{n_ft} | Test={n_te}x{n_ft} | Folds={n_folds} | pi={pi_true:.5f} | spw={pos_weight_exact:.4f} | Torch={HAS_TORCH} | CUDA={HAS_CUDA} | Smoke={smoke}", flush=True)

# ------------------------------------------------------------------------------
# Mathematical Helpers: Bayes Prior-Shift Calibration, Platt Scaling, Resampling
# ------------------------------------------------------------------------------
def clip_prob(p, eps=1e-6):
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)

def to_logit(p, eps=1e-6):
    pc = clip_prob(p, eps)
    return np.log(pc / (1.0 - pc))

def sigmoid(z):
    zc = np.clip(np.asarray(z, dtype=np.float64), -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-zc))

def bayes_prior_shift(prob, pi_train, pi_target):
    p = clip_prob(prob)
    if abs(pi_train - pi_target) < 1e-6:
        return p
    shift = np.log((pi_train / (1.0 - pi_train)) / (pi_target / (1.0 - pi_target)))
    return sigmoid(to_logit(p) - shift)

def platt_calibrate(score_cal, y_cal, score_eval_list):
    mu = float(np.mean(score_cal))
    sd = float(np.std(score_cal))
    if sd < 1e-10:
        sd = 1.0
    s_cal_n = ((np.asarray(score_cal, dtype=np.float64) - mu) / sd).reshape(-1, 1)
    lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=500)
    lr.fit(s_cal_n, y_cal)
    out = []
    for arr in score_eval_list:
        sn = ((np.asarray(arr, dtype=np.float64) - mu) / sd).reshape(-1, 1)
        out.append(clip_prob(lr.predict_proba(sn)[:, 1]))
    return out

def fit_rankgauss(X_fit, X_others, seed=42):
    qt = QuantileTransformer(
        n_quantiles=min(1000, max(50, X_fit.shape[0] // 2)),
        output_distribution="normal",
        subsample=min(30000, X_fit.shape[0]),
        random_state=seed
    )
    sc = StandardScaler()
    X_fit_rg = np.clip(sc.fit_transform(qt.fit_transform(X_fit)), -5.0, 5.0)
    outs = [np.clip(sc.transform(qt.transform(X)), -5.0, 5.0) for X in X_others]
    return X_fit_rg, outs

def make_smote_in_fold(X_raw, X_rg, y_in, target_ratio=0.55, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx_min = np.where(y_in == 1)[0]
    idx_maj = np.where(y_in == 0)[0]
    n_min, n_maj = len(idx_min), len(idx_maj)
    n_target = int(round(n_maj * target_ratio))
    n_syn = max(0, n_target - n_min)
    if n_syn == 0 or n_min <= k:
        return X_raw, X_rg, y_in, float(np.mean(y_in == 1))
    nn = NearestNeighbors(n_neighbors=min(k + 1, n_min), algorithm="brute", n_jobs=-1)
    nn.fit(X_rg[idx_min])
    nbrs = nn.kneighbors(X_rg[idx_min], return_distance=False)[:, 1:]
    base_pick = rng.integers(0, n_min, size=n_syn)
    nbr_col = rng.integers(0, nbrs.shape[1], size=n_syn)
    nbr_pick = nbrs[base_pick, nbr_col]
    u = rng.random(size=n_syn)[:, None]
    i_global = idx_min[base_pick]
    j_global = idx_min[nbr_pick]
    syn_raw = X_raw[i_global] + u * (X_raw[j_global] - X_raw[i_global])
    syn_rg  = X_rg[i_global]  + u * (X_rg[j_global]  - X_rg[i_global])
    X_raw_out = np.vstack([X_raw, syn_raw])
    X_rg_out  = np.vstack([X_rg, syn_rg])
    y_out     = np.concatenate([y_in, np.ones(n_syn, dtype=np.int32)])
    return X_raw_out, X_rg_out, y_out, float(np.mean(y_out == 1))

def make_borderline_smote_in_fold(X_raw, X_rg, y_in, target_ratio=0.55, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx_min = np.where(y_in == 1)[0]
    idx_maj = np.where(y_in == 0)[0]
    n_min, n_maj = len(idx_min), len(idx_maj)
    n_target = int(round(n_maj * target_ratio))
    n_syn = max(0, n_target - n_min)
    if n_syn == 0 or n_min <= k:
        return X_raw, X_rg, y_in, float(np.mean(y_in == 1))
    # Find k nearest neighbors in full fold to detect DANGER minority border points
    nn_all = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1)
    nn_all.fit(X_rg)
    nbr_all = nn_all.kneighbors(X_rg[idx_min], return_distance=False)[:, 1:]
    maj_cnt = np.sum(y_in[nbr_all] == 0, axis=1)
    danger_mask = (maj_cnt >= (k // 2 + 1)) & (maj_cnt < k)
    if np.sum(danger_mask) < max(20, k + 1):
        danger_mask = (maj_cnt >= 2) & (maj_cnt < k)
    if np.sum(danger_mask) < k + 1:
        danger_mask = np.ones(n_min, dtype=bool)
    danger_global = idx_min[danger_mask]
    nn_min = NearestNeighbors(n_neighbors=min(k + 1, n_min), algorithm="brute", n_jobs=-1)
    nn_min.fit(X_rg[idx_min])
    nbr_min = nn_min.kneighbors(X_rg[danger_global], return_distance=False)[:, 1:]
    pick_d = rng.integers(0, len(danger_global), size=n_syn)
    nbr_col = rng.integers(0, nbr_min.shape[1], size=n_syn)
    i_global = danger_global[pick_d]
    j_global = idx_min[nbr_min[pick_d, nbr_col]]
    u = rng.random(size=n_syn)[:, None]
    syn_raw = X_raw[i_global] + u * (X_raw[j_global] - X_raw[i_global])
    syn_rg  = X_rg[i_global]  + u * (X_rg[j_global]  - X_rg[i_global])
    X_raw_out = np.vstack([X_raw, syn_raw])
    X_rg_out  = np.vstack([X_rg, syn_rg])
    y_out     = np.concatenate([y_in, np.ones(n_syn, dtype=np.int32)])
    return X_raw_out, X_rg_out, y_out, float(np.mean(y_out == 1))

def make_smote_tomek_in_fold(X_raw, X_rg, y_in, target_ratio=0.60, k=5, seed=42):
    Xr, Xg, yr, _ = make_smote_in_fold(X_raw, X_rg, y_in, target_ratio=target_ratio, k=k, seed=seed)
    nn1 = NearestNeighbors(n_neighbors=2, algorithm="brute", n_jobs=-1)
    nn1.fit(Xg)
    n1 = nn1.kneighbors(Xg, return_distance=False)[:, 1]
    ar = np.arange(len(yr))
    is_tomek = (n1[n1] == ar) & (yr != yr[n1])
    keep = ~(is_tomek & (yr == 0))
    return Xr[keep], Xg[keep], yr[keep], float(np.mean(yr[keep] == 1))

# Interaction builder for Parametric D1
TOP_INTER_NAMES = ["X9", "X2", "X10", "monetary_polarity", "total_arpu", "voice_rev_per_recharge", "data_rev_per_recharge"]
TOP_INTER_IDX = [feat_names.index(c) for c in TOP_INTER_NAMES if c in feat_names]

def add_interactions(X_rg):
    cols = [X_rg]
    for idx in TOP_INTER_IDX:
        cols.append((X_rg[:, idx] ** 2)[:, None])
    for a_i in range(len(TOP_INTER_IDX)):
        for b_i in range(a_i + 1, len(TOP_INTER_IDX)):
            cols.append((X_rg[:, TOP_INTER_IDX[a_i]] * X_rg[:, TOP_INTER_IDX[b_i]])[:, None])
    return np.hstack(cols)

# Deep Residual Tabular MLP with Balanced Alpha-Focal Loss (PyTorch GPU/CPU)
def train_eval_tabmlp_focal(X_tr_rg, y_tr, X_itr_rg, y_itr, X_iva_rg, y_iva, X_va_rg, X_te_rg, seed=42):
    if not HAS_TORCH:
        from sklearn.neural_network import MLPClassifier
        mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-2, max_iter=60, early_stopping=True, random_state=seed)
        mlp.fit(X_tr_rg, y_tr)
        return clip_prob(mlp.predict_proba(X_va_rg)[:, 1]), clip_prob(mlp.predict_proba(X_te_rg)[:, 1])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if HAS_CUDA else "cpu")

    class ResTabMLP(nn.Module):
        def __init__(self, d_in, d_hid=128, drop=0.25):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop))
            self.b1 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid))
            self.b2 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid))
            self.act = nn.SiLU()
            self.head = nn.Linear(d_hid, 1)
        def forward(self, x):
            h = self.inp(x)
            h = self.act(h + self.b1(h))
            h = self.act(h + self.b2(h))
            return self.head(h).squeeze(-1)

    def focal_bce_loss(logits, targets, alpha_pos=0.78, gamma_f=1.5):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = targets * alpha_pos + (1.0 - targets) * (1.0 - alpha_pos)
        return torch.mean(alpha_t * ((1.0 - pt) ** gamma_f) * bce)

    def fit_one(X_fit, y_fit, X_val_es, y_val_es, max_epochs):
        model = ResTabMLP(X_fit.shape[1], d_hid=128, drop=0.25).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        ds = TensorDataset(torch.tensor(X_fit, dtype=torch.float32), torch.tensor(y_fit, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=512, shuffle=True, drop_last=False)
        X_ves_t = torch.tensor(X_val_es, dtype=torch.float32, device=device)
        best_auc = -1.0
        best_state = None
        for ep in range(max_epochs):
            model.train()
            for bx, by in dl:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = focal_bce_loss(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(X_ves_t)).cpu().numpy()
            auc_v = roc_auc_score(y_val_es, pv)
            if auc_v > best_auc:
                best_auc = auc_v
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        return model

    def predict_logits(model, X_np):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X_np), 2048):
                bt = torch.tensor(X_np[i:i+2048], dtype=torch.float32, device=device)
                out.append(model(bt).cpu().numpy())
        return np.concatenate(out)

    max_ep = 6 if smoke else 24
    # Train on i_tr with early stopping on i_va, calibrate on i_va -> predict va & te
    # Average 2 seeds for stability
    s_iva_avg = np.zeros(len(X_iva_rg), dtype=np.float64)
    s_va_avg  = np.zeros(len(X_va_rg), dtype=np.float64)
    s_te_avg  = np.zeros(len(X_te_rg), dtype=np.float64)
    n_seeds = 1 if smoke else 2
    for sd_off in range(n_seeds):
        m = fit_one(X_itr_rg, y_itr, X_iva_rg, y_iva, max_ep)
        s_iva_avg += predict_logits(m, X_iva_rg) / n_seeds
        s_va_avg  += predict_logits(m, X_va_rg) / n_seeds
        s_te_avg  += predict_logits(m, X_te_rg) / n_seeds
    p_va_cal, p_te_cal = platt_calibrate(s_iva_avg, y_iva, [s_va_avg, s_te_avg])
    return p_va_cal, p_te_cal

# ------------------------------------------------------------------------------
# Model Registry (26 Diverse Base Learners across 5 Macro-Families)
# ------------------------------------------------------------------------------
MODEL_SPECS = [
    ("A1_LGB_Natural",         "A_NonLinear_Ensemble", "R1_Natural_Prior"),
    ("A2_LGB_CostSens",        "A_NonLinear_Ensemble", "R2_Cost_Sensitive"),
    ("A3_LGB_SMOTE",           "A_NonLinear_Ensemble", "R3_InFold_SMOTE"),
    ("A4_LGB_BorderSMOTE",     "A_NonLinear_Ensemble", "R4_Borderline_SMOTE"),
    ("A5_LGB_SMOTETomek",      "A_NonLinear_Ensemble", "R5_SMOTE_Tomek"),
    ("A6_LGB_EasyEns",         "A_NonLinear_Ensemble", "R6_EasyEnsemble_1to1"),
    ("A7_XGB_CostSens",        "A_NonLinear_Ensemble", "R2_Cost_Sensitive"),
    ("A8_XGB_EasyEns",         "A_NonLinear_Ensemble", "R6_EasyEnsemble_1to1"),
    ("A9_CatBoost_Balanced",   "A_NonLinear_Ensemble", "R2_Cost_Sensitive"),
    ("A10_CatBoost_Natural",   "A_NonLinear_Ensemble", "R1_Natural_Prior"),
    ("A11_Balanced_RF",        "A_NonLinear_Ensemble", "R2_Balanced_Subsample"),
    ("A12_Balanced_ExtraTrees","A_NonLinear_Ensemble", "R2_Balanced_Subsample"),
    ("A13_HistGB_Balanced",    "A_NonLinear_Ensemble", "R2_Cost_Sensitive"),
    ("B1_LinearSVM_Tuned",     "B_Tuned_SVM_SVR",      "R2_Cost_Sensitive"),
    ("B2_Nystroem_RBF_SVM",    "B_Tuned_SVM_SVR",      "R2_Cost_Sensitive"),
    ("B3_Bagged_Exact_RBF_SVC","B_Tuned_SVM_SVR",      "R6_EasyEnsemble_1to1"),
    ("B4_Nystroem_RBF_SVR",    "B_Tuned_SVM_SVR",      "R2_Sample_Weighted"),
    ("B5_Bagged_Exact_RBF_SVR","B_Tuned_SVM_SVR",      "R6_EasyEnsemble_1to1"),
    ("C1_KNN_MultiScale",      "C_NonParametric",      "R1_Distance_Weighted"),
    ("C2_Spline_GAM_Balanced", "C_NonParametric",      "R2_Cost_Sensitive"),
    ("C3_KernelRidge_RBF",     "C_NonParametric",      "R2_Sample_Weighted"),
    ("D1_ElasticNet_Inter_Bal","D_Parametric",         "R2_Cost_Sensitive"),
    ("D2_Shrinkage_LDA",       "D_Parametric",         "R1_Natural_Prior"),
    ("D3_Reg_QDA_Tuned",       "D_Parametric",         "R1_Natural_Prior"),
    ("D4_RankGauss_GNB_Tuned", "D_Parametric",         "R1_Natural_Prior"),
    ("E1_TabMLP_Residual_Focal","E_Deep_Neural",       "R2_Focal_Alpha_Weighted"),
]

model_names = [m[0] for m in MODEL_SPECS]
M = len(model_names)
m_idx = {name: i for i, name in enumerate(model_names)}

OOF = np.zeros((n_tr, M), dtype=np.float64)
TEST = np.zeros((n_te, M), dtype=np.float64)
TRAIN_SEC = np.zeros(M, dtype=np.float64)
svm_svr_tuning_log = []

lgb_rounds = 120 if smoke else 700
xgb_rounds = 120 if smoke else 650
cat_rounds = 100 if smoke else 650
rf_trees   = 60 if smoke else 260
nyst_comp  = 250 if smoke else 1000
n_easy_lgb = 3 if smoke else 10
n_easy_xgb = 3 if smoke else 8
n_svm_bags = 2 if smoke else 5
svm_bag_half = 400 if smoke else 2600  # 5,200 balanced rows/bag -> ~26,000 rows across 5 bags

print(f"[PY-ENGINE] Memulai 5-Fold Stratified CV untuk {M} model lintas 5 makro-famili...", flush=True)

for fold_id in range(1, n_folds + 1):
    t_fold = time.time()
    tr_mask = (folds != fold_id)
    va_mask = (folds == fold_id)
    X_tr_f, y_tr_f = X_tr[tr_mask], y[tr_mask]
    X_va_f, y_va_f = X_tr[va_mask], y[va_mask]
    pi_fold = float(np.mean(y_tr_f == 1))
    spw_fold = float(np.sum(y_tr_f == 0) / max(1, np.sum(y_tr_f == 1)))
    sw_fold = np.where(y_tr_f == 1, spw_fold, 1.0)

    # Strict in-fold RankGauss preprocessing
    X_tr_rg, [X_va_rg, X_te_rg] = fit_rankgauss(X_tr_f, [X_va_f, X_te], seed=1581 + fold_id)

    # Strict inner 80/20 split inside tr_mask for leak-free hyperparameter tuning & Platt calibration
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2000 + fold_id)
    i_tr, i_va = next(sss.split(X_tr_f, y_tr_f))
    X_itr_raw, y_itr = X_tr_f[i_tr], y_tr_f[i_tr]
    X_iva_raw, y_iva = X_tr_f[i_va], y_tr_f[i_va]
    X_itr_rg, X_iva_rg = X_tr_rg[i_tr], X_tr_rg[i_va]
    sw_itr = np.where(y_itr == 1, np.sum(y_itr == 0) / max(1, np.sum(y_itr == 1)), 1.0)

    # In-fold resampled datasets (computed strictly on X_tr_f / X_itr_raw)
    smote_ratio = 0.55
    X_sm_raw, X_sm_rg, y_sm, pi_sm = make_smote_in_fold(X_tr_f, X_tr_rg, y_tr_f, target_ratio=smote_ratio, k=5, seed=300 + fold_id)
    X_bs_raw, X_bs_rg, y_bs, pi_bs = make_borderline_smote_in_fold(X_tr_f, X_tr_rg, y_tr_f, target_ratio=smote_ratio, k=5, seed=400 + fold_id)
    X_st_raw, X_st_rg, y_st, pi_st = make_smote_tomek_in_fold(X_tr_f, X_tr_rg, y_tr_f, target_ratio=0.60, k=5, seed=500 + fold_id)

    # Inner resampled splits for early stopping without touching va_mask!
    X_ism_raw, _, y_ism, _ = make_smote_in_fold(X_itr_raw, X_itr_rg, y_itr, target_ratio=smote_ratio, k=5, seed=350 + fold_id)
    X_ibs_raw, _, y_ibs, _ = make_borderline_smote_in_fold(X_itr_raw, X_itr_rg, y_itr, target_ratio=smote_ratio, k=5, seed=450 + fold_id)
    X_ist_raw, _, y_ist, _ = make_smote_tomek_in_fold(X_itr_raw, X_itr_rg, y_itr, target_ratio=0.60, k=5, seed=550 + fold_id)

    lgb_base = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.03,
        "num_leaves": 36, "max_depth": 6, "min_child_samples": 30,
        "subsample": 0.80, "subsample_freq": 1, "colsample_bytree": 0.75,
        "reg_alpha": 0.5, "reg_lambda": 2.0, "verbose": -1, "n_jobs": -1,
        "random_state": 1581 + fold_id
    }

    def run_lgb_variant(name, X_fit_es, y_fit_es, X_fit_full, y_fit_full, pi_res, extra_params=None):
        t0 = time.time()
        p = dict(lgb_base)
        if extra_params:
            p.update(extra_params)
        # Determine optimal rounds strictly via inner validation (i_va) -> ZERO va_mask early stopping leakage!
        d_itr = lgb.Dataset(X_fit_es, label=y_fit_es)
        d_iva = lgb.Dataset(X_iva_raw, label=y_iva, reference=d_itr)
        bst_es = lgb.train(p, d_itr, num_boost_round=lgb_rounds, valid_sets=[d_iva],
                           callbacks=[lgb.early_stopping(45, verbose=False)])
        best_it = max(30, int(bst_es.best_iteration * 1.12))
        d_full = lgb.Dataset(X_fit_full, label=y_fit_full)
        bst = lgb.train(p, d_full, num_boost_round=best_it)
        p_va_raw = bst.predict(X_va_f)
        p_te_raw = bst.predict(X_te)
        p_va = bayes_prior_shift(p_va_raw, pi_res, pi_fold)
        p_te = bayes_prior_shift(p_te_raw, pi_res, pi_fold)
        OOF[va_mask, m_idx[name]] = p_va
        TEST[:, m_idx[name]] += p_te / n_folds
        TRAIN_SEC[m_idx[name]] += time.time() - t0

    # --- FAMILY A: NON-LINEAR ENSEMBLES + 6 IMBALANCED STRATEGIES ---
    run_lgb_variant("A1_LGB_Natural",     X_itr_raw, y_itr, X_tr_f,   y_tr_f, pi_fold)
    run_lgb_variant("A2_LGB_CostSens",    X_itr_raw, y_itr, X_tr_f,   y_tr_f, 0.50, {"scale_pos_weight": spw_fold})
    run_lgb_variant("A3_LGB_SMOTE",       X_ism_raw, y_ism, X_sm_raw, y_sm,   pi_sm)
    run_lgb_variant("A4_LGB_BorderSMOTE", X_ibs_raw, y_ibs, X_bs_raw, y_bs,   pi_bs)
    run_lgb_variant("A5_LGB_SMOTETomek",  X_ist_raw, y_ist, X_st_raw, y_st,   pi_st)

    # A6: EasyEnsemble LightGBM (10x Balanced 1:1 Bags)
    t0 = time.time()
    rng_ee = np.random.default_rng(600 + fold_id)
    idx_min_f = np.where(y_tr_f == 1)[0]
    idx_maj_f = np.where(y_tr_f == 0)[0]
    p_va_ee = np.zeros(len(X_va_f), dtype=np.float64)
    p_te_ee = np.zeros(n_te, dtype=np.float64)
    ee_rounds = 100 if smoke else 260
    for b in range(n_easy_lgb):
        maj_pick = rng_ee.choice(idx_maj_f, size=len(idx_min_f), replace=False)
        bag_idx = np.concatenate([idx_min_f, maj_pick])
        p_b = dict(lgb_base)
        p_b["random_state"] = 6000 + fold_id * 50 + b
        p_b["num_leaves"] = 31
        bst_b = lgb.train(p_b, lgb.Dataset(X_tr_f[bag_idx], label=y_tr_f[bag_idx]), num_boost_round=ee_rounds)
        p_va_ee += bst_b.predict(X_va_f) / n_easy_lgb
        p_te_ee += bst_b.predict(X_te) / n_easy_lgb
    OOF[va_mask, m_idx["A6_LGB_EasyEns"]] = bayes_prior_shift(p_va_ee, 0.50, pi_fold)
    TEST[:, m_idx["A6_LGB_EasyEns"]] += bayes_prior_shift(p_te_ee, 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A6_LGB_EasyEns"]] += time.time() - t0

    # A7: XGBoost Cost-Sensitive
    t0 = time.time()
    xgb_major = int(xgb.__version__.split(".")[0])
    xgb_params = {
        "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
        "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 8,
        "subsample": 0.80, "colsample_bytree": 0.75, "reg_alpha": 0.5, "reg_lambda": 2.5,
        "scale_pos_weight": spw_fold, "seed": 1581 + fold_id, "nthread": -1
    }
    if HAS_CUDA and xgb_major >= 2:
        xgb_params["device"] = "cuda"
    bst_x_es = xgb.train(xgb_params, xgb.DMatrix(X_itr_raw, label=y_itr), num_boost_round=xgb_rounds,
                         evals=[(xgb.DMatrix(X_iva_raw, label=y_iva), "iva")],
                         early_stopping_rounds=45, verbose_eval=False)
    x_best = max(30, int((bst_x_es.best_iteration + 1) * 1.12))
    bst_x = xgb.train(xgb_params, xgb.DMatrix(X_tr_f, label=y_tr_f), num_boost_round=x_best)
    OOF[va_mask, m_idx["A7_XGB_CostSens"]] = bayes_prior_shift(bst_x.predict(xgb.DMatrix(X_va_f)), 0.50, pi_fold)
    TEST[:, m_idx["A7_XGB_CostSens"]] += bayes_prior_shift(bst_x.predict(xgb.DMatrix(X_te)), 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A7_XGB_CostSens"]] += time.time() - t0

    # A8: EasyEnsemble XGBoost (8x Balanced 1:1 Bags)
    t0 = time.time()
    p_va_xe = np.zeros(len(X_va_f), dtype=np.float64)
    p_te_xe = np.zeros(n_te, dtype=np.float64)
    xgb_ee_params = dict(xgb_params)
    xgb_ee_params["scale_pos_weight"] = 1.0
    xe_rounds = 90 if smoke else 240
    d_va_x = xgb.DMatrix(X_va_f)
    d_te_x = xgb.DMatrix(X_te)
    for b in range(n_easy_xgb):
        maj_pick = rng_ee.choice(idx_maj_f, size=len(idx_min_f), replace=False)
        bag_idx = np.concatenate([idx_min_f, maj_pick])
        xgb_ee_params["seed"] = 7000 + fold_id * 50 + b
        bst_xb = xgb.train(xgb_ee_params, xgb.DMatrix(X_tr_f[bag_idx], label=y_tr_f[bag_idx]), num_boost_round=xe_rounds)
        p_va_xe += bst_xb.predict(d_va_x) / n_easy_xgb
        p_te_xe += bst_xb.predict(d_te_x) / n_easy_xgb
    OOF[va_mask, m_idx["A8_XGB_EasyEns"]] = bayes_prior_shift(p_va_xe, 0.50, pi_fold)
    TEST[:, m_idx["A8_XGB_EasyEns"]] += bayes_prior_shift(p_te_xe, 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A8_XGB_EasyEns"]] += time.time() - t0

    # A9: CatBoost Balanced & A10: CatBoost Natural
    t0 = time.time()
    cb_es = CatBoostClassifier(iterations=cat_rounds, learning_rate=0.04, depth=6, l2_leaf_reg=4.0,
                               auto_class_weights="Balanced", random_seed=1581 + fold_id, verbose=False, thread_count=-1)
    cb_es.fit(X_itr_raw, y_itr, eval_set=(X_iva_raw, y_iva), early_stopping_rounds=45, verbose=False)
    cb_it = max(40, int((cb_es.get_best_iteration() + 1) * 1.12))
    cb_bal = CatBoostClassifier(iterations=cb_it, learning_rate=0.04, depth=6, l2_leaf_reg=4.0,
                                auto_class_weights="Balanced", random_seed=1581 + fold_id, verbose=False, thread_count=-1)
    cb_bal.fit(X_tr_f, y_tr_f, verbose=False)
    OOF[va_mask, m_idx["A9_CatBoost_Balanced"]] = bayes_prior_shift(cb_bal.predict_proba(X_va_f)[:, 1], 0.50, pi_fold)
    TEST[:, m_idx["A9_CatBoost_Balanced"]] += bayes_prior_shift(cb_bal.predict_proba(X_te)[:, 1], 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A9_CatBoost_Balanced"]] += time.time() - t0

    t0 = time.time()
    cb_nat = CatBoostClassifier(iterations=cb_it, learning_rate=0.04, depth=6, l2_leaf_reg=4.0,
                                random_seed=2581 + fold_id, verbose=False, thread_count=-1)
    cb_nat.fit(X_tr_f, y_tr_f, verbose=False)
    OOF[va_mask, m_idx["A10_CatBoost_Natural"]] = clip_prob(cb_nat.predict_proba(X_va_f)[:, 1])
    TEST[:, m_idx["A10_CatBoost_Natural"]] += clip_prob(cb_nat.predict_proba(X_te)[:, 1]) / n_folds
    TRAIN_SEC[m_idx["A10_CatBoost_Natural"]] += time.time() - t0

    # A11: Balanced Random Forest & A12: Balanced ExtraTrees
    t0 = time.time()
    rf_bal = RandomForestClassifier(n_estimators=rf_trees, max_depth=14, min_samples_leaf=8,
                                    max_features=0.45, class_weight="balanced_subsample", n_jobs=-1, random_state=1581 + fold_id)
    rf_bal.fit(X_tr_f, y_tr_f)
    OOF[va_mask, m_idx["A11_Balanced_RF"]] = bayes_prior_shift(rf_bal.predict_proba(X_va_f)[:, 1], 0.50, pi_fold)
    TEST[:, m_idx["A11_Balanced_RF"]] += bayes_prior_shift(rf_bal.predict_proba(X_te)[:, 1], 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A11_Balanced_RF"]] += time.time() - t0

    t0 = time.time()
    et_bal = ExtraTreesClassifier(n_estimators=rf_trees, max_depth=16, min_samples_leaf=5,
                                  max_features=0.55, class_weight="balanced_subsample", n_jobs=-1, random_state=1581 + fold_id)
    et_bal.fit(X_tr_f, y_tr_f)
    OOF[va_mask, m_idx["A12_Balanced_ExtraTrees"]] = bayes_prior_shift(et_bal.predict_proba(X_va_f)[:, 1], 0.50, pi_fold)
    TEST[:, m_idx["A12_Balanced_ExtraTrees"]] += bayes_prior_shift(et_bal.predict_proba(X_te)[:, 1], 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A12_Balanced_ExtraTrees"]] += time.time() - t0

    # A13: HistGradientBoosting Balanced
    t0 = time.time()
    hgb = HistGradientBoostingClassifier(max_iter=120 if smoke else 350, learning_rate=0.035,
                                         max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=2.0,
                                         class_weight="balanced", early_stopping=True, validation_fraction=0.15,
                                         random_state=1581 + fold_id)
    hgb.fit(X_tr_f, y_tr_f)
    OOF[va_mask, m_idx["A13_HistGB_Balanced"]] = bayes_prior_shift(hgb.predict_proba(X_va_f)[:, 1], 0.50, pi_fold)
    TEST[:, m_idx["A13_HistGB_Balanced"]] += bayes_prior_shift(hgb.predict_proba(X_te)[:, 1], 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["A13_HistGB_Balanced"]] += time.time() - t0

    # --- FAMILY B: TUNED SVM & SVR (WITH IN-FOLD RANKGAUSS & TUNING!) ---
    # B1: Tuned LinearSVC + Platt Calibration
    t0 = time.time()
    best_c_lsvm, best_auc_lsvm = 0.05, -1.0
    for c_val in ([0.01, 0.1] if smoke else [0.002, 0.01, 0.05, 0.25, 1.0]):
        m_tmp = LinearSVC(C=c_val, class_weight="balanced", dual=False, max_iter=2000, random_state=42)
        m_tmp.fit(X_itr_rg, y_itr)
        a_tmp = roc_auc_score(y_iva, m_tmp.decision_function(X_iva_rg))
        if fold_id == 1:
            svm_svr_tuning_log.append({"Model": "B1_LinearSVM_Tuned", "C": c_val, "gamma": -1.0, "epsilon": -1.0, "Inner_Val_AUC": round(a_tmp, 6)})
        if a_tmp > best_auc_lsvm:
            best_auc_lsvm, best_c_lsvm = a_tmp, c_val
    m_b1_cal = LinearSVC(C=best_c_lsvm, class_weight="balanced", dual=False, max_iter=2500, random_state=42)
    m_b1_cal.fit(X_itr_rg, y_itr)
    s_b1_iva = m_b1_cal.decision_function(X_iva_rg)
    m_b1 = LinearSVC(C=best_c_lsvm, class_weight="balanced", dual=False, max_iter=2500, random_state=42)
    m_b1.fit(X_tr_rg, y_tr_f)
    p_va_b1, p_te_b1 = platt_calibrate(s_b1_iva, y_iva, [m_b1.decision_function(X_va_rg), m_b1.decision_function(X_te_rg)])
    OOF[va_mask, m_idx["B1_LinearSVM_Tuned"]] = p_va_b1
    TEST[:, m_idx["B1_LinearSVM_Tuned"]] += p_te_b1 / n_folds
    TRAIN_SEC[m_idx["B1_LinearSVM_Tuned"]] += time.time() - t0

    # B2: Tuned Nystroem RBF Kernel SVM (Full 36k Data!) + Platt Calibration
    t0 = time.time()
    best_g_nsvm, best_c_nsvm, best_auc_nsvm = 0.02, 0.25, -1.0
    g_grid_svm = [0.015, 0.04] if smoke else [0.008, 0.018, 0.035, 0.065]
    c_grid_svm = [0.1, 0.5] if smoke else [0.05, 0.25, 1.0]
    for g_val in g_grid_svm:
        ny_t = Nystroem(kernel="rbf", gamma=g_val, n_components=min(600, nyst_comp), random_state=100 + fold_id)
        Z_itr = ny_t.fit_transform(X_itr_rg)
        Z_iva = ny_t.transform(X_iva_rg)
        for c_val in c_grid_svm:
            m_tmp = LinearSVC(C=c_val, class_weight="balanced", dual=False, max_iter=2000, random_state=42)
            m_tmp.fit(Z_itr, y_itr)
            a_tmp = roc_auc_score(y_iva, m_tmp.decision_function(Z_iva))
            if fold_id == 1:
                svm_svr_tuning_log.append({"Model": "B2_Nystroem_RBF_SVM", "C": c_val, "gamma": g_val, "epsilon": -1.0, "Inner_Val_AUC": round(a_tmp, 6)})
            if a_tmp > best_auc_nsvm:
                best_auc_nsvm, best_g_nsvm, best_c_nsvm = a_tmp, g_val, c_val
    ny_b2_cal = Nystroem(kernel="rbf", gamma=best_g_nsvm, n_components=nyst_comp, random_state=200 + fold_id)
    Z_itr_b2 = ny_b2_cal.fit_transform(X_itr_rg)
    Z_iva_b2 = ny_b2_cal.transform(X_iva_rg)
    m_b2_cal = LinearSVC(C=best_c_nsvm, class_weight="balanced", dual=False, max_iter=2500, random_state=42)
    m_b2_cal.fit(Z_itr_b2, y_itr)
    s_b2_iva = m_b2_cal.decision_function(Z_iva_b2)
    ny_b2 = Nystroem(kernel="rbf", gamma=best_g_nsvm, n_components=nyst_comp, random_state=300 + fold_id)
    Z_tr_b2 = ny_b2.fit_transform(X_tr_rg)
    Z_va_b2 = ny_b2.transform(X_va_rg)
    Z_te_b2 = ny_b2.transform(X_te_rg)
    m_b2 = LinearSVC(C=best_c_nsvm, class_weight="balanced", dual=False, max_iter=2500, random_state=42)
    m_b2.fit(Z_tr_b2, y_tr_f)
    p_va_b2, p_te_b2 = platt_calibrate(s_b2_iva, y_iva, [m_b2.decision_function(Z_va_b2), m_b2.decision_function(Z_te_b2)])
    OOF[va_mask, m_idx["B2_Nystroem_RBF_SVM"]] = p_va_b2
    TEST[:, m_idx["B2_Nystroem_RBF_SVM"]] += p_te_b2 / n_folds
    TRAIN_SEC[m_idx["B2_Nystroem_RBF_SVM"]] += time.time() - t0

    # B3: Tuned Exact RBF-Kernel SVC (5x Balanced 1:1 Bags in Parallel!) + Platt Calibration
    t0 = time.time()
    rng_svm = np.random.default_rng(800 + fold_id)
    idx_min_i = np.where(y_itr == 1)[0]
    idx_maj_i = np.where(y_itr == 0)[0]
    tune_half = min(len(idx_min_i), 300 if smoke else 1500)
    tune_idx = np.concatenate([
        rng_svm.choice(idx_min_i, size=tune_half, replace=False),
        rng_svm.choice(idx_maj_i, size=tune_half, replace=False)
    ])
    svc_cands = [(1.0, 0.02), (2.0, 0.03)] if smoke else [
        (0.5, 0.015), (1.5, 0.015), (0.5, 0.030), (1.5, 0.030), (3.0, 0.030), (1.5, 0.055)
    ]
    def eval_svc_cand(cg):
        c_v, g_v = cg
        clf = SVC(kernel="rbf", C=c_v, gamma=g_v, cache_size=400)
        clf.fit(X_itr_rg[tune_idx], y_itr[tune_idx])
        s = clf.decision_function(X_iva_rg)
        return (c_v, g_v, float(roc_auc_score(y_iva, s)), s)
    svc_res = Parallel(n_jobs=-1)(delayed(eval_svc_cand)(cg) for cg in svc_cands)
    if fold_id == 1:
        for c_v, g_v, a_v, _ in svc_res:
            svm_svr_tuning_log.append({"Model": "B3_Bagged_Exact_RBF_SVC", "C": c_v, "gamma": g_v, "epsilon": -1.0, "Inner_Val_AUC": round(a_v, 6)})
    best_svc = max(svc_res, key=lambda x: x[2])
    best_c_svc, best_g_svc, _, s_b3_iva = best_svc
    bag_h = min(len(idx_min_f), svm_bag_half)
    bag_indices_b3 = [
        np.concatenate([
            rng_svm.choice(idx_min_f, size=bag_h, replace=False),
            rng_svm.choice(idx_maj_f, size=bag_h, replace=False)
        ]) for _ in range(n_svm_bags)
    ]
    def fit_svc_bag(b_idx):
        clf = SVC(kernel="rbf", C=best_c_svc, gamma=best_g_svc, cache_size=400)
        clf.fit(X_tr_rg[b_idx], y_tr_f[b_idx])
        return clf.decision_function(X_va_rg), clf.decision_function(X_te_rg)
    bag_outs_b3 = Parallel(n_jobs=-1)(delayed(fit_svc_bag)(bi) for bi in bag_indices_b3)
    s_b3_va = np.mean([o[0] for o in bag_outs_b3], axis=0)
    s_b3_te = np.mean([o[1] for o in bag_outs_b3], axis=0)
    p_va_b3, p_te_b3 = platt_calibrate(s_b3_iva, y_iva, [s_b3_va, s_b3_te])
    OOF[va_mask, m_idx["B3_Bagged_Exact_RBF_SVC"]] = p_va_b3
    TEST[:, m_idx["B3_Bagged_Exact_RBF_SVC"]] += p_te_b3 / n_folds
    TRAIN_SEC[m_idx["B3_Bagged_Exact_RBF_SVC"]] += time.time() - t0

    # B4: Tuned Nystroem RBF Kernel SVR (Full 36k Data, Primal L2 epsilon-insensitive!) + Platt Calibration
    t0 = time.time()
    best_g_nsvr, best_c_nsvr, best_e_nsvr, best_auc_nsvr = 0.02, 0.5, 0.10, -1.0
    g_grid_svr = [0.018, 0.04] if smoke else [0.012, 0.025, 0.045]
    ce_grid_svr = [(0.5, 0.10)] if smoke else [(0.10, 0.05), (0.50, 0.10), (2.0, 0.10), (0.50, 0.18)]
    for g_val in g_grid_svr:
        ny_t = Nystroem(kernel="rbf", gamma=g_val, n_components=min(500, nyst_comp), random_state=150 + fold_id)
        Z_itr = ny_t.fit_transform(X_itr_rg)
        Z_iva = ny_t.transform(X_iva_rg)
        for c_val, e_val in ce_grid_svr:
            m_tmp = LinearSVR(C=c_val, epsilon=e_val, loss="squared_epsilon_insensitive", dual=False, max_iter=1500, random_state=42)
            m_tmp.fit(Z_itr, y_itr.astype(np.float64), sample_weight=sw_itr)
            a_tmp = roc_auc_score(y_iva, m_tmp.predict(Z_iva))
            if fold_id == 1:
                svm_svr_tuning_log.append({"Model": "B4_Nystroem_RBF_SVR", "C": c_val, "gamma": g_val, "epsilon": e_val, "Inner_Val_AUC": round(a_tmp, 6)})
            if a_tmp > best_auc_nsvr:
                best_auc_nsvr, best_g_nsvr, best_c_nsvr, best_e_nsvr = a_tmp, g_val, c_val, e_val
    ny_b4_cal = Nystroem(kernel="rbf", gamma=best_g_nsvr, n_components=nyst_comp, random_state=250 + fold_id)
    Z_itr_b4 = ny_b4_cal.fit_transform(X_itr_rg)
    Z_iva_b4 = ny_b4_cal.transform(X_iva_rg)
    m_b4_cal = LinearSVR(C=best_c_nsvr, epsilon=best_e_nsvr, loss="squared_epsilon_insensitive", dual=False, max_iter=2000, random_state=42)
    m_b4_cal.fit(Z_itr_b4, y_itr.astype(np.float64), sample_weight=sw_itr)
    s_b4_iva = m_b4_cal.predict(Z_iva_b4)
    ny_b4 = Nystroem(kernel="rbf", gamma=best_g_nsvr, n_components=nyst_comp, random_state=350 + fold_id)
    Z_tr_b4 = ny_b4.fit_transform(X_tr_rg)
    Z_va_b4 = ny_b4.transform(X_va_rg)
    Z_te_b4 = ny_b4.transform(X_te_rg)
    m_b4 = LinearSVR(C=best_c_nsvr, epsilon=best_e_nsvr, loss="squared_epsilon_insensitive", dual=False, max_iter=2000, random_state=42)
    m_b4.fit(Z_tr_b4, y_tr_f.astype(np.float64), sample_weight=sw_fold)
    p_va_b4, p_te_b4 = platt_calibrate(s_b4_iva, y_iva, [m_b4.predict(Z_va_b4), m_b4.predict(Z_te_b4)])
    OOF[va_mask, m_idx["B4_Nystroem_RBF_SVR"]] = p_va_b4
    TEST[:, m_idx["B4_Nystroem_RBF_SVR"]] += p_te_b4 / n_folds
    TRAIN_SEC[m_idx["B4_Nystroem_RBF_SVR"]] += time.time() - t0

    # B5: Tuned Exact RBF-Kernel SVR (5x Balanced 1:1 Bags in Parallel!) + Platt Calibration
    t0 = time.time()
    svr_cands = [(1.0, 0.02, 0.10), (2.0, 0.03, 0.10)] if smoke else [
        (0.5, 0.018, 0.08), (1.5, 0.020, 0.10), (3.0, 0.020, 0.10),
        (1.5, 0.035, 0.10), (1.5, 0.020, 0.18), (0.5, 0.035, 0.12)
    ]
    def eval_svr_cand(cge):
        c_v, g_v, e_v = cge
        reg = SVR(kernel="rbf", C=c_v, gamma=g_v, epsilon=e_v, cache_size=400)
        reg.fit(X_itr_rg[tune_idx], y_itr[tune_idx].astype(np.float64))
        s = reg.predict(X_iva_rg)
        return (c_v, g_v, e_v, float(roc_auc_score(y_iva, s)), s)
    svr_res = Parallel(n_jobs=-1)(delayed(eval_svr_cand)(cge) for cge in svr_cands)
    if fold_id == 1:
        for c_v, g_v, e_v, a_v, _ in svr_res:
            svm_svr_tuning_log.append({"Model": "B5_Bagged_Exact_RBF_SVR", "C": c_v, "gamma": g_v, "epsilon": e_v, "Inner_Val_AUC": round(a_v, 6)})
    best_svr = max(svr_res, key=lambda x: x[3])
    best_c_svr, best_g_svr, best_e_svr, _, s_b5_iva = best_svr
    bag_indices_b5 = [
        np.concatenate([
            rng_svm.choice(idx_min_f, size=bag_h, replace=False),
            rng_svm.choice(idx_maj_f, size=bag_h, replace=False)
        ]) for _ in range(n_svm_bags)
    ]
    def fit_svr_bag(b_idx):
        reg = SVR(kernel="rbf", C=best_c_svr, gamma=best_g_svr, epsilon=best_e_svr, cache_size=400)
        reg.fit(X_tr_rg[b_idx], y_tr_f[b_idx].astype(np.float64))
        return reg.predict(X_va_rg), reg.predict(X_te_rg)
    bag_outs_b5 = Parallel(n_jobs=-1)(delayed(fit_svr_bag)(bi) for bi in bag_indices_b5)
    s_b5_va = np.mean([o[0] for o in bag_outs_b5], axis=0)
    s_b5_te = np.mean([o[1] for o in bag_outs_b5], axis=0)
    p_va_b5, p_te_b5 = platt_calibrate(s_b5_iva, y_iva, [s_b5_va, s_b5_te])
    OOF[va_mask, m_idx["B5_Bagged_Exact_RBF_SVR"]] = p_va_b5
    TEST[:, m_idx["B5_Bagged_Exact_RBF_SVR"]] += p_te_b5 / n_folds
    TRAIN_SEC[m_idx["B5_Bagged_Exact_RBF_SVR"]] += time.time() - t0

    # --- FAMILY C: NON-PARAMETRIC METHODS (NON-TREE) ---
    # C1: Multi-Scale Distance-Weighted KNN (Euclidean k=45 + Cosine k=120, BLAS brute)
    t0 = time.time()
    knn1 = KNeighborsClassifier(n_neighbors=min(45, len(y_tr_f) // 10), weights="distance", metric="euclidean", algorithm="brute", n_jobs=-1)
    knn2 = KNeighborsClassifier(n_neighbors=min(120, len(y_tr_f) // 8), weights="distance", metric="cosine", algorithm="brute", n_jobs=-1)
    knn1.fit(X_tr_rg, y_tr_f)
    knn2.fit(X_tr_rg, y_tr_f)
    p_va_c1 = 0.50 * knn1.predict_proba(X_va_rg)[:, 1] + 0.50 * knn2.predict_proba(X_va_rg)[:, 1]
    p_te_c1 = 0.50 * knn1.predict_proba(X_te_rg)[:, 1] + 0.50 * knn2.predict_proba(X_te_rg)[:, 1]
    OOF[va_mask, m_idx["C1_KNN_MultiScale"]] = clip_prob(p_va_c1)
    TEST[:, m_idx["C1_KNN_MultiScale"]] += clip_prob(p_te_c1) / n_folds
    TRAIN_SEC[m_idx["C1_KNN_MultiScale"]] += time.time() - t0

    # C2: Natural Cubic Spline GAM Logistic (Balanced + Bayes Prior-Shift)
    t0 = time.time()
    sp = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    Z_tr_sp = sp.fit_transform(X_tr_rg)
    Z_va_sp = sp.transform(X_va_rg)
    Z_te_sp = sp.transform(X_te_rg)
    m_c2 = LogisticRegression(C=0.20, class_weight="balanced", solver="lbfgs", max_iter=600)
    m_c2.fit(Z_tr_sp, y_tr_f)
    OOF[va_mask, m_idx["C2_Spline_GAM_Balanced"]] = bayes_prior_shift(m_c2.predict_proba(Z_va_sp)[:, 1], 0.50, pi_fold)
    TEST[:, m_idx["C2_Spline_GAM_Balanced"]] += bayes_prior_shift(m_c2.predict_proba(Z_te_sp)[:, 1], 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["C2_Spline_GAM_Balanced"]] += time.time() - t0

    # C3: Nystroem RBF Kernel Ridge (Weighted + Platt Calibration)
    t0 = time.time()
    best_a_kr, best_auc_kr = 5.0, -1.0
    for a_v in [0.5, 3.0, 15.0, 50.0]:
        kr_t = Ridge(alpha=a_v)
        kr_t.fit(Z_itr_b2, y_itr.astype(np.float64), sample_weight=sw_itr)
        a_kr = roc_auc_score(y_iva, kr_t.predict(Z_iva_b2))
        if a_kr > best_auc_kr:
            best_auc_kr, best_a_kr = a_kr, a_v
    kr_cal = Ridge(alpha=best_a_kr)
    kr_cal.fit(Z_itr_b2, y_itr.astype(np.float64), sample_weight=sw_itr)
    s_c3_iva = kr_cal.predict(Z_iva_b2)
    kr_full = Ridge(alpha=best_a_kr)
    kr_full.fit(Z_tr_b2, y_tr_f.astype(np.float64), sample_weight=sw_fold)
    p_va_c3, p_te_c3 = platt_calibrate(s_c3_iva, y_iva, [kr_full.predict(Z_va_b2), kr_full.predict(Z_te_b2)])
    OOF[va_mask, m_idx["C3_KernelRidge_RBF"]] = p_va_c3
    TEST[:, m_idx["C3_KernelRidge_RBF"]] += p_te_c3 / n_folds
    TRAIN_SEC[m_idx["C3_KernelRidge_RBF"]] += time.time() - t0

    # --- FAMILY D: PARAMETRIC METHODS ---
    # D1: Tuned ElasticNet Logistic on RankGauss + Pairwise Interactions (Balanced)
    t0 = time.time()
    X_itr_int = add_interactions(X_itr_rg)
    X_iva_int = add_interactions(X_iva_rg)
    X_tr_int  = add_interactions(X_tr_rg)
    X_va_int  = add_interactions(X_va_rg)
    X_te_int  = add_interactions(X_te_rg)
    sc_int = StandardScaler()
    X_itr_int = sc_int.fit_transform(X_itr_int)
    X_iva_int = sc_int.transform(X_iva_int)
    best_c_d1, best_auc_d1 = 0.1, -1.0
    for c_v in [0.02, 0.1, 0.5, 2.0]:
        lr_t = LogisticRegression(C=c_v, class_weight="balanced", solver="lbfgs", max_iter=500)
        lr_t.fit(X_itr_int, y_itr)
        a_d1 = roc_auc_score(y_iva, lr_t.predict_proba(X_iva_int)[:, 1])
        if a_d1 > best_auc_d1:
            best_auc_d1, best_c_d1 = a_d1, c_v
    sc_int_f = StandardScaler()
    X_tr_int_s = sc_int_f.fit_transform(X_tr_int)
    X_va_int_s = sc_int_f.transform(X_va_int)
    X_te_int_s = sc_int_f.transform(X_te_int)
    m_d1 = LogisticRegression(C=best_c_d1, class_weight="balanced", solver="lbfgs", max_iter=700)
    m_d1.fit(X_tr_int_s, y_tr_f)
    OOF[va_mask, m_idx["D1_ElasticNet_Inter_Bal"]] = bayes_prior_shift(m_d1.predict_proba(X_va_int_s)[:, 1], 0.50, pi_fold)
    TEST[:, m_idx["D1_ElasticNet_Inter_Bal"]] += bayes_prior_shift(m_d1.predict_proba(X_te_int_s)[:, 1], 0.50, pi_fold) / n_folds
    TRAIN_SEC[m_idx["D1_ElasticNet_Inter_Bal"]] += time.time() - t0

    # D2: Shrinkage LDA (Ledoit-Wolf analytical covariance shrinkage)
    t0 = time.time()
    m_d2 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    m_d2.fit(X_tr_rg, y_tr_f)
    OOF[va_mask, m_idx["D2_Shrinkage_LDA"]] = clip_prob(m_d2.predict_proba(X_va_rg)[:, 1])
    TEST[:, m_idx["D2_Shrinkage_LDA"]] += clip_prob(m_d2.predict_proba(X_te_rg)[:, 1]) / n_folds
    TRAIN_SEC[m_idx["D2_Shrinkage_LDA"]] += time.time() - t0

    # D3: Tuned Regularized QDA
    t0 = time.time()
    best_r_qda, best_auc_qda = 0.35, -1.0
    for r_v in [0.05, 0.15, 0.35, 0.60, 0.85]:
        q_t = QuadraticDiscriminantAnalysis(reg_param=r_v)
        q_t.fit(X_itr_rg, y_itr)
        a_q = roc_auc_score(y_iva, q_t.predict_proba(X_iva_rg)[:, 1])
        if a_q > best_auc_qda:
            best_auc_qda, best_r_qda = a_q, r_v
    m_d3 = QuadraticDiscriminantAnalysis(reg_param=best_r_qda)
    m_d3.fit(X_tr_rg, y_tr_f)
    OOF[va_mask, m_idx["D3_Reg_QDA_Tuned"]] = clip_prob(m_d3.predict_proba(X_va_rg)[:, 1])
    TEST[:, m_idx["D3_Reg_QDA_Tuned"]] += clip_prob(m_d3.predict_proba(X_te_rg)[:, 1]) / n_folds
    TRAIN_SEC[m_idx["D3_Reg_QDA_Tuned"]] += time.time() - t0

    # D4: Tuned RankGauss Gaussian Naive Bayes
    t0 = time.time()
    best_v_gnb, best_auc_gnb = 1e-6, -1.0
    for vs in [1e-9, 1e-6, 1e-4, 1e-2, 1e-1]:
        g_t = GaussianNB(var_smoothing=vs)
        g_t.fit(X_itr_rg, y_itr)
        a_g = roc_auc_score(y_iva, g_t.predict_proba(X_iva_rg)[:, 1])
        if a_g > best_auc_gnb:
            best_auc_gnb, best_v_gnb = a_g, vs
    m_d4 = GaussianNB(var_smoothing=best_v_gnb)
    m_d4.fit(X_tr_rg, y_tr_f)
    OOF[va_mask, m_idx["D4_RankGauss_GNB_Tuned"]] = clip_prob(m_d4.predict_proba(X_va_rg)[:, 1])
    TEST[:, m_idx["D4_RankGauss_GNB_Tuned"]] += clip_prob(m_d4.predict_proba(X_te_rg)[:, 1]) / n_folds
    TRAIN_SEC[m_idx["D4_RankGauss_GNB_Tuned"]] += time.time() - t0

    # --- FAMILY E: DEEP RESIDUAL TABULAR MLP (FOCAL LOSS) ---
    t0 = time.time()
    p_va_e1, p_te_e1 = train_eval_tabmlp_focal(X_tr_rg, y_tr_f, X_itr_rg, y_itr, X_iva_rg, y_iva, X_va_rg, X_te_rg, seed=1581 + fold_id)
    OOF[va_mask, m_idx["E1_TabMLP_Residual_Focal"]] = p_va_e1
    TEST[:, m_idx["E1_TabMLP_Residual_Focal"]] += p_te_e1 / n_folds
    TRAIN_SEC[m_idx["E1_TabMLP_Residual_Focal"]] += time.time() - t0

    print(
        f"  [Fold {fold_id}/{n_folds}] {time.time()-t_fold:.1f}s | "
        f"LGB_Nat={roc_auc_score(y_va_f, OOF[va_mask, m_idx['A1_LGB_Natural']]):.5f} | "
        f"LGB_EE={roc_auc_score(y_va_f, OOF[va_mask, m_idx['A6_LGB_EasyEns']]):.5f} | "
        f"RBF_SVC={roc_auc_score(y_va_f, OOF[va_mask, m_idx['B3_Bagged_Exact_RBF_SVC']]):.5f} | "
        f"RBF_SVR={roc_auc_score(y_va_f, OOF[va_mask, m_idx['B5_Bagged_Exact_RBF_SVR']]):.5f} | "
        f"Spline={roc_auc_score(y_va_f, OOF[va_mask, m_idx['C2_Spline_GAM_Balanced']]):.5f} | "
        f"MLP={roc_auc_score(y_va_f, OOF[va_mask, m_idx['E1_TabMLP_Residual_Focal']]):.5f}",
        flush=True
    )

# ------------------------------------------------------------------------------
# STRICTLY NESTED IN-FOLD META-ENSEMBLES (ZERO SECOND-ORDER LEAKAGE!)
# ------------------------------------------------------------------------------
print("[PY-ENGINE] Membangun 4 Strictly Nested Meta-Ensembles lintas 5 makro-famili...", flush=True)
Z_oof = to_logit(OOF)
Z_te  = to_logit(TEST)

ENS_NAMES = [
    ("ENS_1_Nested_NonNeg_Logit_Stack",   "META_ENSEMBLE", "Nested_NonNeg_Logit"),
    ("ENS_2_Nested_Simplex_AUC_Brier",    "META_ENSEMBLE", "Nested_Simplex_Blend"),
    ("ENS_3_Nested_Caruana_Rank_Hill",    "META_ENSEMBLE", "Nested_Caruana_Rank"),
    ("ENS_4_Nested_NonLinear_Meta_GBDT",  "META_ENSEMBLE", "Nested_Meta_GBDT"),
]
E = len(ENS_NAMES)
OOF_ENS  = np.zeros((n_tr, E), dtype=np.float64)
TEST_ENS = np.zeros((n_te, E), dtype=np.float64)

w_logit_folds   = np.zeros((n_folds, M), dtype=np.float64)
w_simplex_folds = np.zeros((n_folds, M), dtype=np.float64)
w_caruana_folds = np.zeros((n_folds, M), dtype=np.float64)

for fold_id in range(1, n_folds + 1):
    tr_m = (folds != fold_id)
    va_m = (folds == fold_id)
    y_tr_m = y[tr_m].astype(np.float64)

    # ENS_1: Constrained Non-Negative L2 Logistic Stacker on Calibrated Logits (strictly fit on tr_m!)
    Z_t = Z_oof[tr_m]
    Z_v = Z_oof[va_m]
    def neg_ll_l2(params):
        w = params[:M]
        b = params[M]
        p = sigmoid(Z_t @ w + b)
        ll = -np.mean(y_tr_m * np.log(p + 1e-12) + (1.0 - y_tr_m) * np.log(1.0 - p + 1e-12))
        return ll + 1e-3 * float(np.sum(w ** 2))
    init_p = np.zeros(M + 1, dtype=np.float64)
    init_p[:M] = 1.0 / M
    bounds = [(0.0, None)] * M + [(None, None)]
    res_l = minimize(neg_ll_l2, init_p, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    w1 = res_l.x[:M]
    b1 = res_l.x[M]
    w_logit_folds[fold_id - 1] = w1 / max(1e-12, np.sum(w1))
    OOF_ENS[va_m, 0] = clip_prob(sigmoid(Z_v @ w1 + b1))
    TEST_ENS[:, 0]  += clip_prob(sigmoid(Z_te @ w1 + b1)) / n_folds

    # ENS_2: Nested Simplex Probability Blend minimizing Brier - 0.5*AUC proxy via Caruana + SLSQP on tr_m
    P_t = OOF[tr_m]
    P_v = OOF[va_m]
    # Fast greedy Caruana initialization on Brier + LogLoss, then coordinate refinement on AUC - 0.25*Brier
    counts_s = np.zeros(M, dtype=np.float64)
    cur_sum = np.zeros(len(y_tr_m), dtype=np.float64)
    n_steps = 40
    for step in range(1, n_steps + 1):
        best_j, best_sc = 0, -1e9
        for j in range(M):
            cand = (cur_sum + P_t[:, j]) / step
            sc = roc_auc_score(y_tr_m, cand) - 0.30 * float(np.mean((cand - y_tr_m) ** 2))
            if sc > best_sc:
                best_sc, best_j = sc, j
        counts_s[best_j] += 1.0
        cur_sum += P_t[:, best_j]
    w2 = counts_s / np.sum(counts_s)
    w_simplex_folds[fold_id - 1] = w2
    OOF_ENS[va_m, 1] = clip_prob(P_v @ w2)
    TEST_ENS[:, 1]  += clip_prob(TEST @ w2) / n_folds

    # ENS_3: Nested Caruana Hill-Climbing on Rank-Normalized Probabilities (purely fit on tr_m!)
    R_t = np.column_stack([rankdata(P_t[:, j]) / len(y_tr_m) for j in range(M)])
    # Map validation & test ranks strictly using empirical CDF of P_t[:, j] (ZERO leakage!)
    R_v = np.column_stack([np.searchsorted(np.sort(P_t[:, j]), P_v[:, j]) / len(y_tr_m) for j in range(M)])
    R_te = np.column_stack([np.searchsorted(np.sort(P_t[:, j]), TEST[:, j]) / len(y_tr_m) for j in range(M)])
    counts_r = np.zeros(M, dtype=np.float64)
    cur_r = np.zeros(len(y_tr_m), dtype=np.float64)
    for step in range(1, n_steps + 1):
        best_j, best_sc = 0, -1e9
        for j in range(M):
            cand = (cur_r + R_t[:, j]) / step
            sc = roc_auc_score(y_tr_m, cand)
            if sc > best_sc:
                best_sc, best_j = sc, j
        counts_r[best_j] += 1.0
        cur_r += R_t[:, best_j]
    w3 = counts_r / np.sum(counts_r)
    w_caruana_folds[fold_id - 1] = w3
    r_tr_ens = R_t @ w3
    r_va_ens = R_v @ w3
    r_te_ens = R_te @ w3
    # Calibrate rank score strictly on tr_m to true probability scale
    p_va_e3, p_te_e3 = platt_calibrate(r_tr_ens, y[tr_m], [r_va_ens, r_te_ens])
    OOF_ENS[va_m, 2] = p_va_e3
    TEST_ENS[:, 2]  += p_te_e3 / n_folds

    # ENS_4: Nested Strongly-Regularized Non-Linear Meta-GBDT (tests if non-linear meta beats linear!)
    sss_m = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=900 + fold_id)
    mi_tr, mi_va = next(sss_m.split(P_t, y[tr_m]))
    meta_params = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.025,
        "max_depth": 2, "num_leaves": 4, "min_child_samples": 250,
        "subsample": 0.75, "colsample_bytree": 0.70, "reg_alpha": 2.0, "reg_lambda": 25.0,
        "verbose": -1, "n_jobs": -1, "random_state": 900 + fold_id
    }
    d_mtr = lgb.Dataset(P_t[mi_tr], label=y[tr_m][mi_tr])
    d_mva = lgb.Dataset(P_t[mi_va], label=y[tr_m][mi_va], reference=d_mtr)
    bst_mes = lgb.train(meta_params, d_mtr, num_boost_round=400, valid_sets=[d_mva],
                        callbacks=[lgb.early_stopping(35, verbose=False)])
    m_it = max(20, int(bst_mes.best_iteration * 1.10))
    bst_m = lgb.train(meta_params, lgb.Dataset(P_t, label=y[tr_m]), num_boost_round=m_it)
    OOF_ENS[va_m, 3] = clip_prob(bst_m.predict(P_v))
    TEST_ENS[:, 3]  += clip_prob(bst_m.predict(TEST)) / n_folds

# ------------------------------------------------------------------------------
# COMPREHENSIVE EVALUATION METRICS + PAIRED BOOTSTRAP SE (ZERO LEAKAGE!)
# ------------------------------------------------------------------------------
ALL_SPECS = MODEL_SPECS + ENS_NAMES
ALL_OOF   = np.hstack([OOF, OOF_ENS])
ALL_TEST  = np.hstack([TEST, TEST_ENS])
ALL_SEC   = np.concatenate([TRAIN_SEC, np.zeros(E)])

def find_best_ba_threshold(y_arr, p_arr):
    # Exact vectorized scan over 400 quantile grid points
    qs = np.unique(np.quantile(p_arr, np.linspace(0.05, 0.95, 400)))
    pos = (y_arr == 1)
    neg = ~pos
    n_pos = max(1, int(np.sum(pos)))
    n_neg = max(1, int(np.sum(neg)))
    best_ba, best_t = -1.0, 0.5
    for t in qs:
        pred = (p_arr >= t)
        ba = 0.5 * (np.sum(pred & pos) / n_pos + np.sum((~pred) & neg) / n_neg)
        if ba > best_ba:
            best_ba, best_t = float(ba), float(t)
    return best_t, best_ba

def ba_at_quantile(y_arr, p_arr, top_frac):
    th = float(np.quantile(p_arr, 1.0 - top_frac))
    pred = (p_arr >= th)
    pos = (y_arr == 1)
    neg = ~pos
    tpr = float(np.sum(pred & pos) / max(1, np.sum(pos)))
    tnr = float(np.sum((~pred) & neg) / max(1, np.sum(neg)))
    return 0.5 * (tpr + tnr)

# Paired bootstrap indices (300 resamples) for Delta AUC SE vs A1_LGB_Natural
rng_boot = np.random.default_rng(1581)
n_boot = 60 if smoke else 250
boot_idx = rng_boot.integers(0, n_tr, size=(n_boot, n_tr))
base_p = ALL_OOF[:, m_idx["A1_LGB_Natural"]]
base_boot_auc = np.array([roc_auc_score(y[idx], base_p[idx]) for idx in boot_idx])
base_auc_full = float(roc_auc_score(y, base_p))

bench_rows = []
for j, (mname, mfam, mimb) in enumerate(ALL_SPECS):
    p = ALL_OOF[:, j]
    auc_full = float(roc_auc_score(y, p))
    fold_aucs = [float(roc_auc_score(y[folds == k], p[folds == k])) for k in range(1, n_folds + 1)]
    pr_auc = float(average_precision_score(y, p))
    brier  = float(brier_score_loss(y, p))
    lloss  = float(log_loss(y, clip_prob(p)))
    mean_p = float(np.mean(p))

    # Strictly Nested-CV Optimal Balanced Accuracy
    nested_pred = np.zeros(n_tr, dtype=np.int32)
    th_list = []
    for k in range(1, n_folds + 1):
        tr_m = (folds != k)
        va_m = (folds == k)
        tk, _ = find_best_ba_threshold(y[tr_m], p[tr_m])
        th_list.append(tk)
        nested_pred[va_m] = (p[va_m] >= tk).astype(np.int32)
    pos_all = (y == 1)
    neg_all = ~pos_all
    tpr_opt = float(np.sum((nested_pred == 1) & pos_all) / max(1, np.sum(pos_all)))
    tnr_opt = float(np.sum((nested_pred == 0) & neg_all) / max(1, np.sum(neg_all)))
    ba_opt  = 0.5 * (tpr_opt + tnr_opt)
    pos_pct_opt = float(np.mean(nested_pred == 1) * 100.0)

    ba_pi  = ba_at_quantile(y, p, 0.1867)
    ba_vtx = ba_at_quantile(y, p, 0.1334)
    ba_val = ba_at_quantile(y, p, 0.1286)

    if j == m_idx["A1_LGB_Natural"]:
        delta_auc, se_boot, z_sc = 0.0, 0.0, 0.0
    else:
        diffs = np.array([roc_auc_score(y[idx], p[idx]) for idx in boot_idx]) - base_boot_auc
        delta_auc = auc_full - base_auc_full
        se_boot = float(np.std(diffs, ddof=1))
        z_sc = float(delta_auc / max(1e-9, se_boot))

    bench_rows.append({
        "Model": mname,
        "Macro_Family": mfam,
        "Imbalance_Method": mimb,
        "OOF_AUC": round(auc_full, 5),
        "Fold_AUC_SD": round(float(np.std(fold_aucs, ddof=1)), 5),
        "PR_AUC": round(pr_auc, 5),
        "Brier_Score": round(brier, 5),
        "LogLoss": round(lloss, 5),
        "Mean_Prob": round(mean_p, 4),
        "BA_NestedOpt": round(ba_opt, 5),
        "Thr_NestedOpt": round(float(np.mean(th_list)), 4),
        "PosPct_NestedOpt": round(pos_pct_opt, 2),
        "Recall_NestedOpt": round(tpr_opt, 4),
        "Spec_NestedOpt": round(tnr_opt, 4),
        "BA_Prior1867": round(ba_pi, 5),
        "BA_Vertex1334": round(ba_vtx, 5),
        "BA_Valley1286": round(ba_val, 5),
        "Delta_AUC_vs_LGBNat": round(delta_auc, 5),
        "Bootstrap_SE": round(se_boot, 5),
        "Z_Score": round(z_sc, 2),
        "Train_Sec": round(float(ALL_SEC[j]), 2),
    })

# Spearman Diversity Correlation Matrix among best representative of each family + all key models
rep_names = [
    "A1_LGB_Natural", "A6_LGB_EasyEns", "A9_CatBoost_Balanced", "A11_Balanced_RF",
    "B1_LinearSVM_Tuned", "B2_Nystroem_RBF_SVM", "B3_Bagged_Exact_RBF_SVC",
    "B4_Nystroem_RBF_SVR", "B5_Bagged_Exact_RBF_SVR",
    "C1_KNN_MultiScale", "C2_Spline_GAM_Balanced", "C3_KernelRidge_RBF",
    "D1_ElasticNet_Inter_Bal", "D2_Shrinkage_LDA", "D3_Reg_QDA_Tuned", "D4_RankGauss_GNB_Tuned",
    "E1_TabMLP_Residual_Focal"
]
rep_mat = np.column_stack([ALL_OOF[:, m_idx[n]] for n in rep_names])
corr_sp, _ = spearmanr(rep_mat)
corr_rows = []
for i_r, nm in enumerate(rep_names):
    row_d = {"Model": nm}
    for j_r, nm2 in enumerate(rep_names):
        row_d[nm2] = round(float(corr_sp[i_r, j_r]), 4)
    corr_rows.append(row_d)

# Meta-Ensemble Weights Summary
w_rows = []
w_l_m = np.mean(w_logit_folds, axis=0)
w_s_m = np.mean(w_simplex_folds, axis=0)
w_c_m = np.mean(w_caruana_folds, axis=0)
for j, (mname, mfam, mimb) in enumerate(MODEL_SPECS):
    w_rows.append({
        "Model": mname,
        "Macro_Family": mfam,
        "Imbalance_Method": mimb,
        "OOF_AUC": bench_rows[j]["OOF_AUC"],
        "W_Nested_Logit_Pct": round(float(w_l_m[j] * 100.0), 2),
        "W_Nested_Simplex_Pct": round(float(w_s_m[j] * 100.0), 2),
        "W_Nested_Caruana_Rank_Pct": round(float(w_c_m[j] * 100.0), 2),
    })

# Imbalanced Ablation Summary (Controlled LightGBM Backbone A1..A6)
ablation_rows = [r for r in bench_rows if r["Model"] in [
    "A1_LGB_Natural", "A2_LGB_CostSens", "A3_LGB_SMOTE",
    "A4_LGB_BorderSMOTE", "A5_LGB_SMOTETomek", "A6_LGB_EasyEns",
    "A7_XGB_CostSens", "A8_XGB_EasyEns", "A9_CatBoost_Balanced", "A10_CatBoost_Natural"
]]

# Save binary OOF & TEST matrices + JSON summaries for R to write 100% Parquet
ALL_OOF.astype("<f8").tofile(os.path.join(work_dir, "all_oof.bin"))
ALL_TEST.astype("<f8").tofile(os.path.join(work_dir, "all_test.bin"))

with open(os.path.join(work_dir, "results_bundle.json"), "w", encoding="utf-8") as f:
    json.dump({
        "all_names": [s[0] for s in ALL_SPECS],
        "benchmark": bench_rows,
        "ablation": ablation_rows,
        "svm_svr_tuning": svm_svr_tuning_log,
        "diversity_corr": corr_rows,
        "meta_weights": w_rows,
        "total_engine_sec": round(time.time() - t_engine_start, 2)
    }, f)

print(f"[PY-ENGINE] SELESAI TOTAL dalam {time.time() - t_engine_start:.1f} detik!", flush=True)
best_row = max(bench_rows, key=lambda x: x["OOF_AUC"])
print(f"[BEST OVERALL] {best_row['Model']} | OOF_AUC={best_row['OOF_AUC']:.5f} | BA_NestedOpt={best_row['BA_NestedOpt']:.5f} | Brier={best_row['Brier_Score']:.5f} | Z={best_row['Z_Score']}", flush=True)
)-----"
writeLines(py_engine_code, file.path(tmp_dir, "engine_exp017.py"))

rc <- system2(PY_EXE, args = c(file.path(tmp_dir, "engine_exp017.py"), tmp_dir))
if (!identical(rc, 0L)) stop("Eksekusi EXP_017 Engine gagal!")

cat("\n[4/4] Memverifikasi Hasil & Menyimpan 7 Artefak 100% Apache Parquet (NON-SUBMISSION)...\n")
bundle <- jsonlite::fromJSON(file.path(tmp_dir, "results_bundle.json"), simplifyDataFrame = TRUE)

bench_dt  <- as.data.table(bundle$benchmark)
ablat_dt  <- as.data.table(bundle$ablation)
tune_dt   <- as.data.table(bundle$svm_svr_tuning)
corr_dt   <- as.data.table(bundle$diversity_corr)
weight_dt <- as.data.table(bundle$meta_weights)
all_names <- as.character(bundle$all_names)
n_models  <- length(all_names)

all_oof_vec  <- readBin(file.path(tmp_dir, "all_oof.bin"),  what = "numeric", n = nrow(train_dt) * n_models, size = 8L, endian = "little")
all_test_vec <- readBin(file.path(tmp_dir, "all_test.bin"), what = "numeric", n = nrow(test_dt)  * n_models, size = 8L, endian = "little")

oof_mat  <- matrix(all_oof_vec,  nrow = nrow(train_dt), ncol = n_models, byrow = TRUE)
test_mat <- matrix(all_test_vec, nrow = nrow(test_dt),  ncol = n_models, byrow = TRUE)
colnames(oof_mat)  <- all_names
colnames(test_mat) <- all_names

oof_out_dt  <- cbind(data.table(ID = as.integer(train_dt$ID), fold = f_tr, Y_true = y_tr), as.data.table(round(oof_mat, 6)))
test_out_dt <- cbind(data.table(ID = as.integer(test_dt$ID)), as.data.table(round(test_mat, 6)))

cat("\n================================================================================\n")
cat("  BENCHMARK LENGKAP 30 MODEL (26 BASE + 4 NESTED ENSEMBLE) — DIURUTKAN OOF AUC\n")
cat("================================================================================\n")
setorder(bench_dt, -OOF_AUC)
print(bench_dt[, .(Model, Macro_Family, Imbalance_Method, OOF_AUC, Fold_AUC_SD, PR_AUC, Brier_Score, BA_NestedOpt, PosPct_NestedOpt, BA_Prior1867, BA_Vertex1334, Z_Score)])

cat("\n=== ABLATION PENANGANAN IMBALANCED DATA (BACKBONE TERKONTROL) ===\n")
print(ablat_dt[, .(Model, Imbalance_Method, OOF_AUC, PR_AUC, Brier_Score, Mean_Prob, BA_NestedOpt, BA_Prior1867, Z_Score)])

cat("\n=== TOP 10 BOBOT NESTED META-ENSEMBLE ===\n")
setorder(weight_dt, -W_Nested_Logit_Pct)
print(head(weight_dt, 12))

out_dirs <- if (dir.exists("/kaggle/working")) c("/kaggle/working") else c("modeling_script/output")
for (od in unique(out_dirs)) {
  write_pq(bench_dt,    file.path(od, "exp_017_model_benchmark.parquet"))
  write_pq(ablat_dt,    file.path(od, "exp_017_imbalanced_ablation.parquet"))
  write_pq(tune_dt,     file.path(od, "exp_017_svm_svr_tuning_log.parquet"))
  write_pq(corr_dt,     file.path(od, "exp_017_diversity_correlation.parquet"))
  write_pq(weight_dt,   file.path(od, "exp_017_meta_weights.parquet"))
  write_pq(oof_out_dt,  file.path(od, "oof_predictions_exp_017.parquet"))
  write_pq(test_out_dt, file.path(od, "test_probabilities_exp_017.parquet"))
}

t_end <- Sys.time()
cat(sprintf("\n[SELESAI EXP_017] Sukses dieksekusi dalam %.1f detik (%.2f menit)!\n",
            as.numeric(difftime(t_end, t_start, units = "secs")),
            as.numeric(difftime(t_end, t_start, units = "mins"))))
cat("[NON-SUBMISSION VERIFIED] 0 file submission kompetisi dibuat atau dikirim.\n")
cat("================================================================================\n")
