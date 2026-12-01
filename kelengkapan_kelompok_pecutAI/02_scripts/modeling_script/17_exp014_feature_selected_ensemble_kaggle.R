# ==============================================================================
# 17_exp014_feature_selected_ensemble_kaggle.R — EXP_014: Feature Selected Ensemble
# (Curated 30-Feature Multi-Family Super-Ensemble & Soft Distillation on Cloud)
# Proyek    : KAGGLE_AUTO_WIN (Praktikum Sains Data STA1581 — pecutAI)
# Lingkungan: Kaggle Cloud Kernel (Non-Submit Private Execution) / Local Fallback
# Aturan    : 100% Bahasa R | 100% Apache Parquet (.parquet) | Zero Leakage | Zero CSV
# ==============================================================================

t_start <- Sys.time()
cat("######################################################################\n")
cat("# EXP_014: FEATURE SELECTED MULTI-FAMILY ENSEMBLE & SOFT DISTILLATION #\n")
cat("######################################################################\n\n")

args_cli   <- commandArgs(trailingOnly = TRUE)
SMOKE_TEST <- "--smoke-test" %in% args_cli

options(timeout = 10)

find_py_exe <- function() {
  cands <- unique(c(
    Sys.getenv("KAGGLE_PY_EXE", unset = ""),
    Sys.getenv("RETICULATE_PYTHON", unset = ""),
    "/usr/bin/python3",
    "/opt/conda/bin/python",
    "C:/Users/eman/AppData/Local/Programs/Python/Python312/python.exe",
    unname(Sys.which("python")),
    unname(Sys.which("python3"))
  ))
  cands <- cands[nzchar(cands) & file.exists(cands)]
  cands <- cands[!grepl("WindowsApps", cands, ignore.case = TRUE)]
  for (pc in cands) {
    rc <- suppressWarnings(system2(pc, args = c("-c", "import numpy, sklearn"), stdout = FALSE, stderr = FALSE))
    if (identical(rc, 0L)) return(pc)
  }
  if (identical(Sys.info()[["sysname"]], "Linux") && length(cands) > 0L) cands[1L] else ""
}
PY_EXE <- find_py_exe()
cat(sprintf("[ENV] Python bridge: %s\n", ifelse(nzchar(PY_EXE), PY_EXE, "<none (Kaggle Cloud execution required)>")))

ensure_r_pkg <- function(pkg, optional = TRUE) {
  if (requireNamespace(pkg, quietly = TRUE)) return(TRUE)
  has_net <- identical(Sys.getenv("KAGGLE_HAS_INTERNET"), "1")
  if (!has_net) {
    cat(sprintf("[SETUP-FAST] Internet non-aktif, melewati instalasi '%s' (menggunakan I/O PyArrow).\n", pkg))
    return(FALSE)
  }
  cat(sprintf("[SETUP] Menginstal paket R '%s'...\n", pkg))
  ok <- tryCatch({
    install.packages(pkg, quiet = TRUE)
    requireNamespace(pkg, quietly = TRUE)
  }, error = function(e) {
    if (!optional) stop(e)
    cat(sprintf("[SETUP-WARN] Paket '%s' dilewati: %s\n", pkg, conditionMessage(e)))
    FALSE
  })
  ok
}

if (!requireNamespace("data.table", quietly = TRUE)) ensure_r_pkg("data.table", optional = FALSE)
if (!requireNamespace("jsonlite", quietly = TRUE))   ensure_r_pkg("jsonlite",   optional = FALSE)

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
})

HAS_NANOPARQUET <- ensure_r_pkg("nanoparquet", optional = TRUE)
HAS_ARROW       <- if (!HAS_NANOPARQUET) ensure_r_pkg("arrow", optional = TRUE) else FALSE

# I/O Handlers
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
    "tbl = pa.table(arrays, names=names)",
    "pq.write_table(tbl, meta['out'], compression='snappy')"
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
    "        arr = col.to_numpy().astype('<i4')",
    "        arr.tofile(os.path.join(out_dir, fn + '.bin'))",
    "        meta['cols'].append({'name': name, 'dtype': 'int32', 'file': os.path.join(out_dir, fn + '.bin')})",
    "    elif pa.types.is_floating(t):",
    "        arr = col.to_numpy().astype('<f8')",
    "        arr.tofile(os.path.join(out_dir, fn + '.bin'))",
    "        meta['cols'].append({'name': name, 'dtype': 'float64', 'file': os.path.join(out_dir, fn + '.bin')})",
    "    else:",
    "        s_list = [str(x) for x in col.to_pylist()]",
    "        with open(os.path.join(out_dir, fn + '.json'), 'w', encoding='utf-8') as sf: json.dump(s_list, sf)",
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
    if (cmeta$dtype == "int32") {
      cols_list[[cmeta$name]] <- readBin(cmeta$file, what = "integer", n = n_rows, size = 4L, endian = "little")
    } else if (cmeta$dtype == "float64") {
      cols_list[[cmeta$name]] <- readBin(cmeta$file, what = "numeric", n = n_rows, size = 8L, endian = "little")
    } else {
      cols_list[[cmeta$name]] <- unlist(jsonlite::fromJSON(cmeta$file))
    }
  }
  as.data.table(cols_list)
}

read_pq <- function(path) {
  if (HAS_NANOPARQUET) as.data.table(nanoparquet::read_parquet(path))
  else if (HAS_ARROW) as.data.table(arrow::read_parquet(path))
  else read_pq_via_pyarrow(path)
}

write_pq <- function(dt, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  if (HAS_NANOPARQUET) nanoparquet::write_parquet(as.data.frame(dt), path)
  else if (HAS_ARROW) arrow::write_parquet(as.data.frame(dt), path)
  else write_pq_via_pyarrow(dt, path)
}

# ------------------------------------------------------------------------------
# 1. Pemuatan Data & Rekayasa 30 Fitur Terkurasi (Feature Selection Results)
# ------------------------------------------------------------------------------
build_curated_30_features <- function(dt, med_arpu_ref = NULL, med_rec_ref = NULL) {
  d <- copy(dt)

  # 1. total_arpu
  d[, total_arpu := X2 + X6 + X9]
  
  if (is.null(med_arpu_ref)) med_arpu_ref <- median(d$total_arpu)
  if (is.null(med_rec_ref))  med_rec_ref  <- median(d$X10)

  # 2. Rasio Transaksi & Pembelanjaan
  d[, data_rev_per_recharge  := X9 / (X10 + 0.1)]
  d[, voice_rev_per_recharge := X2 / (X10 + 0.1)]
  d[, recharge_per_region    := X10 / (X11 + 0.1)]
  d[, share_rev_voice        := X2 / (total_arpu + 1.0)]
  d[, share_rev_sms          := X6 / (total_arpu + 1.0)]
  
  # 3. Efisiensi & Durasi Panggilan
  d[, avg_call_duration      := X1 / (X3 + 0.1)]
  d[, rev_per_call_min       := X2 / (X1 + 0.1)]
  d[, rev_per_call_freq      := X2 / (X3 + 0.1)]
  d[, rev_per_mb             := X9 / (X8 + 0.1)]
  d[, offnet_call_mins       := X1 * (1.0 - pmin(1.0, pmax(0, X5)))]
  d[, offnet_sms_rev         := X6 * (1.0 - pmin(1.0, pmax(0, X7)))]
  d[, is_zero_data           := as.integer(X8 == 0)]
  
  # 4. Sinyal Makro Perbankan & Polaritas Moneter
  d[, cross_operator_rev     := (1.0 - pmin(1.0, pmax(0, X5))) * (1.0 - pmin(1.0, pmax(0, X7))) * total_arpu]
  d[, flag_vip_banking       := as.integer(total_arpu >= 40000 & (total_arpu / (X10 + 0.1)) >= 15000 & X11 >= 2)]
  d[, arpu_per_call_minute   := total_arpu / (X1 + 0.1)]
  d[, monetary_polarity      := (pmax(0, total_arpu)^1.5) / (pmax(0, X10) + 0.1)]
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
  } else {
    set.seed(42)
    create_folds <- function(y, k = 5L) {
      y <- factor(y); nc <- table(y); fv <- integer(length(y))
      for (i in seq_along(nc)) {
        sv <- rep(seq_len(k), nc[i] %/% k)
        if (nc[i] %% k > 0L) sv <- c(sv, sample(seq_len(k), nc[i] %% k))
        fv[which(y == dimnames(nc)[[1L]][i])] <- sample(sv)
      }
      fv
    }
    tr[, fold := create_folds(tr$Y, k = 5L)]
  }

  list(train = tr, test = ts)
}

cat("[1/4] Memuat dataset kompetisi & validasi fold...\n")
raw_data <- load_data()
tr_raw   <- raw_data$train
ts_raw   <- raw_data$test

if (SMOKE_TEST) {
  cat("[SMOKE-TEST] Menggunakan subset 2.000 baris untuk verifikasi cepat...\n")
  tr_raw <- tr_raw[1:2000]
  ts_raw <- ts_raw[1:500]
}

cat(sprintf("   - Data Latih: %d baris (Prior Y=1: %.2f%%)\n", nrow(tr_raw), mean(tr_raw$Y)*100))
cat(sprintf("   - Data Uji  : %d baris\n", nrow(ts_raw)))

cat("\n[2/4] Rekayasa 30 Fitur Terkurasi (Hasil Seleksi Boruta + mRMR)...\n")
fe_tr_res <- build_curated_30_features(tr_raw)
train_dt  <- fe_tr_res$dt

fe_ts_res <- build_curated_30_features(ts_raw, med_arpu_ref = fe_tr_res$med_arpu, med_rec_ref = fe_tr_res$med_rec)
test_dt   <- fe_ts_res$dt

target_col <- "Y"
id_col     <- "ID"
fold_col   <- "fold"

feature_cols <- setdiff(colnames(train_dt), c(id_col, target_col, fold_col))
cat(sprintf("   - Total Fitur Terkurasi: %d fitur\n", length(feature_cols)))
print(feature_cols)

# Simpan matriks ke biner sementara untuk eksekusi Python Engine berkecepatan tinggi
tmp_dir <- tempfile("exp014_bin_")
dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

y_tr <- as.integer(train_dt[[target_col]])
f_tr <- as.integer(train_dt[[fold_col]])

writeBin(y_tr, file.path(tmp_dir, "y_train.bin"), size = 4L, endian = "little")
writeBin(f_tr, file.path(tmp_dir, "fold_train.bin"), size = 4L, endian = "little")

X_tr_mat <- as.matrix(train_dt[, ..feature_cols])
X_ts_mat <- as.matrix(test_dt[, ..feature_cols])

writeBin(as.double(t(X_tr_mat)), file.path(tmp_dir, "X_train.bin"), size = 8L, endian = "little")
writeBin(as.double(t(X_ts_mat)), file.path(tmp_dir, "X_test.bin"),  size = 8L, endian = "little")

meta_payload <- list(
  n_train = nrow(X_tr_mat),
  n_test  = nrow(X_ts_mat),
  n_feat  = ncol(X_tr_mat),
  features= feature_cols,
  n_folds = length(unique(f_tr)),
  smoke   = SMOKE_TEST
)
jsonlite::write_json(meta_payload, file.path(tmp_dir, "meta.json"), auto_unbox = TRUE)

# ------------------------------------------------------------------------------
# 2. Skrip Python Engine: Multi-Family Modeling, Super-Ensemble & Distillation
# ------------------------------------------------------------------------------
cat("\n[3/4] Meluncurkan Multi-Family Modeling Engine (LightGBM, CatBoost, XGBoost, ExtraTrees & Distillation)...\n")

py_engine_code <- '
import json, os, sys, time
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize

with open(os.path.join(sys.argv[1], "meta.json"), "r") as f:
    meta = json.load(f)

n_tr = meta["n_train"]
n_te = meta["n_test"]
n_ft = meta["n_feat"]
n_folds = meta["n_folds"]
smoke = meta["smoke"]

y = np.fromfile(os.path.join(sys.argv[1], "y_train.bin"), dtype="<i4")
folds = np.fromfile(os.path.join(sys.argv[1], "fold_train.bin"), dtype="<i4")
X_tr = np.fromfile(os.path.join(sys.argv[1], "X_train.bin"), dtype="<f8").reshape(n_tr, n_ft)
X_te = np.fromfile(os.path.join(sys.argv[1], "X_test.bin"),  dtype="<f8").reshape(n_te, n_ft)

print(f"[PY-ENGINE] Memulai 5-Fold CV pada {n_tr} data latih dan {n_ft} fitur terpilih...", flush=True)

oof_lgb = np.zeros(n_tr, dtype=np.float64)
oof_xgb = np.zeros(n_tr, dtype=np.float64)
oof_cat = np.zeros(n_tr, dtype=np.float64)
oof_et  = np.zeros(n_tr, dtype=np.float64)

test_lgb = np.zeros(n_te, dtype=np.float64)
test_xgb = np.zeros(n_te, dtype=np.float64)
test_cat = np.zeros(n_te, dtype=np.float64)
test_et  = np.zeros(n_te, dtype=np.float64)

lgb_rounds = 100 if smoke else 600
xgb_rounds = 100 if smoke else 500
cat_rounds = 80 if smoke else 450
et_trees   = 50 if smoke else 220

for fold_id in range(1, n_folds + 1):
    tr_mask = (folds != fold_id)
    va_mask = (folds == fold_id)
    
    X_tr_f, y_tr_f = X_tr[tr_mask], y[tr_mask]
    X_va_f, y_va_f = X_tr[va_mask], y[va_mask]
    
    # 1. LightGBM (Curated)
    dtr_lgb = lgb.Dataset(X_tr_f, label=y_tr_f)
    dva_lgb = lgb.Dataset(X_va_f, label=y_va_f, reference=dtr_lgb)
    params_lgb = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 42,
        "max_depth": 6,
        "subsample": 0.82,
        "colsample_bytree": 0.78,
        "reg_alpha": 0.3,
        "reg_lambda": 1.5,
        "verbose": -1,
        "n_jobs": 4,
        "random_state": 42 + fold_id
    }
    bst_lgb = lgb.train(params_lgb, dtr_lgb, num_boost_round=lgb_rounds, valid_sets=[dva_lgb],
                        callbacks=[lgb.early_stopping(40, verbose=False)])
    oof_lgb[va_mask] = bst_lgb.predict(X_va_f)
    test_lgb += bst_lgb.predict(X_te) / n_folds

    # 2. XGBoost (Curated)
    dtr_xgb = xgb.DMatrix(X_tr_f, label=y_tr_f)
    dva_xgb = xgb.DMatrix(X_va_f, label=y_va_f)
    dte_xgb = xgb.DMatrix(X_te)
    params_xgb = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.035,
        "max_depth": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_lambda": 2.0,
        "nthread": 4,
        "seed": 42 + fold_id
    }
    bst_xgb = xgb.train(params_xgb, dtr_xgb, num_boost_round=xgb_rounds, evals=[(dva_xgb, "val")],
                        early_stopping_rounds=35, verbose_eval=False)
    oof_xgb[va_mask] = bst_xgb.predict(dva_xgb)
    test_xgb += bst_xgb.predict(dte_xgb) / n_folds

    # 3. CatBoost (Curated)
    cb = CatBoostClassifier(
        iterations=cat_rounds,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=4.0,
        random_seed=42 + fold_id,
        verbose=False,
        thread_count=4
    )
    cb.fit(X_tr_f, y_tr_f, eval_set=(X_va_f, y_va_f), early_stopping_rounds=35, verbose=False)
    oof_cat[va_mask] = cb.predict_proba(X_va_f)[:, 1]
    test_cat += cb.predict_proba(X_te)[:, 1] / n_folds

    # 4. ExtraTrees (Variance Reducer)
    et = ExtraTreesClassifier(
        n_estimators=et_trees,
        max_depth=12,
        min_samples_leaf=3,
        class_weight={0: 1.0, 1: 3.2},
        n_jobs=4,
        random_state=42 + fold_id
    )
    et.fit(X_tr_f, y_tr_f)
    oof_et[va_mask] = et.predict_proba(X_va_f)[:, 1]
    test_et += et.predict_proba(X_te)[:, 1] / n_folds
    
    print(f"   [Fold {fold_id}/{n_folds}] LGBM AUC: {roc_auc_score(y_va_f, oof_lgb[va_mask]):.5f} | XGB: {roc_auc_score(y_va_f, oof_xgb[va_mask]):.5f} | Cat: {roc_auc_score(y_va_f, oof_cat[va_mask]):.5f}", flush=True)

auc_lgb = roc_auc_score(y, oof_lgb)
auc_xgb = roc_auc_score(y, oof_xgb)
auc_cat = roc_auc_score(y, oof_cat)
auc_et  = roc_auc_score(y, oof_et)

print(f"[MODEL AUC] LightGBM: {auc_lgb:.5f} | XGBoost: {auc_xgb:.5f} | CatBoost: {auc_cat:.5f} | ExtraTrees: {auc_et:.5f}", flush=True)

# 5. Super-Ensemble Simplex Optimization (Nelder-Mead / Brier & AUC)
OOF_M = np.column_stack([oof_lgb, oof_xgb, oof_cat, oof_et])
TE_M  = np.column_stack([test_lgb, test_xgb, test_cat, test_et])

def loss_func(weights):
    w = np.maximum(0, weights)
    if w.sum() == 0: return 1.0
    w = w / w.sum()
    p_blend = OOF_M @ w
    auc = roc_auc_score(y, p_blend)
    brier = np.mean((p_blend - y)**2)
    return - (auc - 0.25 * brier)

res_opt = minimize(loss_func, [0.35, 0.25, 0.25, 0.15], method="Nelder-Mead", options={"maxiter": 200})
opt_w = np.maximum(0, res_opt.x)
opt_w = opt_w / opt_w.sum()

oof_super = OOF_M @ opt_w
test_super = TE_M @ opt_w
auc_super = roc_auc_score(y, oof_super)
print(f"[SUPER-ENSEMBLE AUC] {auc_super:.5f} (Weights: LGB={opt_w[0]:.3f}, XGB={opt_w[1]:.3f}, Cat={opt_w[2]:.3f}, ET={opt_w[3]:.3f})", flush=True)

# 6. Soft Manifold Distillation Student
print("[DISTILLATION] Melatih Student Regressor pada Soft Probabilities Super-Ensemble...", flush=True)
oof_student = np.zeros(n_tr, dtype=np.float64)
test_student = np.zeros(n_te, dtype=np.float64)

for fold_id in range(1, n_folds + 1):
    tr_mask = (folds != fold_id)
    va_mask = (folds == fold_id)
    
    # Soft target dari Super-Ensemble
    y_soft_tr = oof_super[tr_mask]
    y_soft_va = oof_super[va_mask]
    
    dtr_s = lgb.Dataset(X_tr[tr_mask], label=y_soft_tr)
    dva_s = lgb.Dataset(X_tr[va_mask], label=y_soft_va, reference=dtr_s)
    
    sparams = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "num_leaves": 36,
        "max_depth": 6,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
        "verbose": -1,
        "n_jobs": 4,
        "random_state": 100 + fold_id
    }
    s_bst = lgb.train(sparams, dtr_s, num_boost_round=lgb_rounds, valid_sets=[dva_s],
                      callbacks=[lgb.early_stopping(40, verbose=False)])
    oof_student[va_mask] = s_bst.predict(X_tr[va_mask])
    test_student += s_bst.predict(X_te) / n_folds

auc_student = roc_auc_score(y, oof_student)
fidelity_auc = roc_auc_score((oof_super >= np.median(oof_super)).astype(int), oof_student)
print(f"[STUDENT AUC] Ground-Truth AUC: {auc_student:.5f} | Fidelitas thd Super-Ensemble: {fidelity_auc:.5f}", flush=True)

# Simpan semua output probabilitas ke binary
oof_super.astype("<f8").tofile(os.path.join(sys.argv[1], "oof_super.bin"))
oof_student.astype("<f8").tofile(os.path.join(sys.argv[1], "oof_student.bin"))
oof_lgb.astype("<f8").tofile(os.path.join(sys.argv[1], "oof_lgb.bin"))
oof_xgb.astype("<f8").tofile(os.path.join(sys.argv[1], "oof_xgb.bin"))
oof_cat.astype("<f8").tofile(os.path.join(sys.argv[1], "oof_cat.bin"))
oof_et.astype("<f8").tofile(os.path.join(sys.argv[1], "oof_et.bin"))

test_super.astype("<f8").tofile(os.path.join(sys.argv[1], "test_super.bin"))
test_student.astype("<f8").tofile(os.path.join(sys.argv[1], "test_student.bin"))

# Catat metrik ke summary JSON
summary_out = {
    "auc_lgb": float(auc_lgb),
    "auc_xgb": float(auc_xgb),
    "auc_cat": float(auc_cat),
    "auc_et": float(auc_et),
    "auc_super": float(auc_super),
    "auc_student": float(auc_student),
    "fidelity_auc": float(fidelity_auc),
    "weights": [float(w) for w in opt_w]
}
with open(os.path.join(sys.argv[1], "summary.json"), "w") as f:
    json.dump(summary_out, f)
print("[PY-ENGINE] Selesai dengan sukses!", flush=True)
'
writeLines(py_engine_code, file.path(tmp_dir, "engine.py"))

rc <- system2(PY_EXE, args = c(file.path(tmp_dir, "engine.py"), tmp_dir))
if (!identical(rc, 0L)) stop("Eksekusi Python Modeling Engine gagal!")

# ------------------------------------------------------------------------------
# 3. Analisis Metrik & Ambang Batas Keputusan (R Evaluator)
# ------------------------------------------------------------------------------
cat("\n[4/4] Membaca Hasil & Mengevaluasi Kinerja Metrik pada Berbagai Threshold...\n")

n_tr <- nrow(train_dt)
n_te <- nrow(test_dt)

oof_super   <- readBin(file.path(tmp_dir, "oof_super.bin"),   what = "numeric", n = n_tr, size = 8L, endian = "little")
oof_student <- readBin(file.path(tmp_dir, "oof_student.bin"), what = "numeric", n = n_tr, size = 8L, endian = "little")
oof_lgb     <- readBin(file.path(tmp_dir, "oof_lgb.bin"),     what = "numeric", n = n_tr, size = 8L, endian = "little")
oof_xgb     <- readBin(file.path(tmp_dir, "oof_xgb.bin"),     what = "numeric", n = n_tr, size = 8L, endian = "little")
oof_cat     <- readBin(file.path(tmp_dir, "oof_cat.bin"),     what = "numeric", n = n_tr, size = 8L, endian = "little")
oof_et      <- readBin(file.path(tmp_dir, "oof_et.bin"),      what = "numeric", n = n_tr, size = 8L, endian = "little")

test_super   <- readBin(file.path(tmp_dir, "test_super.bin"),   what = "numeric", n = n_te, size = 8L, endian = "little")
test_student <- readBin(file.path(tmp_dir, "test_student.bin"), what = "numeric", n = n_te, size = 8L, endian = "little")

summary_json <- jsonlite::fromJSON(file.path(tmp_dir, "summary.json"))

calc_metrics <- function(y, p, thresh_val, label) {
  pred <- as.integer(p >= thresh_val)
  tp <- sum(pred == 1 & y == 1)
  tn <- sum(pred == 0 & y == 0)
  fp <- sum(pred == 1 & y == 0)
  fn <- sum(pred == 0 & y == 1)
  
  tpr <- tp / (tp + fn)
  tnr <- tn / (tn + fp)
  ba  <- 0.5 * (tpr + tnr)
  prec <- if ((tp + fp) > 0) tp / (tp + fp) else 0
  f1   <- if ((prec + tpr) > 0) 2 * (prec * tpr) / (prec + tpr) else 0
  
  data.table(
    Model     = label,
    Threshold = thresh_val,
    Pos_Count = tp + fp,
    Pos_Pct   = round((tp + fp) / length(y) * 100, 2),
    Balanced_Acc = round(ba, 5),
    Precision = round(prec, 4),
    Recall    = round(tpr, 4),
    Specificity = round(tnr, 4),
    F1_Score  = round(f1, 4)
  )
}

# Ambang Batas Spesifik
th_pi    <- quantile(oof_student, 1.0 - 0.1867)
th_vtx   <- quantile(oof_student, 1.0 - 0.1334)
th_val   <- quantile(oof_student, 1.0 - 0.1286)
th_con   <- quantile(oof_student, 1.0 - 0.1200)

cat("\n======================================================================\n")
cat("  EVALUASI METRIK EXP_014 PADA BERBAGAI AMBANG BATAS (OOF STUDENT)\n")
cat("======================================================================\n")
metrics_table <- rbind(
  calc_metrics(y_tr, oof_student, th_pi,  "Student @ Prior Bayes (18.67%)"),
  calc_metrics(y_tr, oof_student, th_vtx, "Student @ Kaggle Vertex (13.34%)"),
  calc_metrics(y_tr, oof_student, th_val, "Student @ Density Valley (12.86%)"),
  calc_metrics(y_tr, oof_student, th_con, "Student @ Conservative (12.00%)")
)
print(metrics_table)

# ------------------------------------------------------------------------------
# 4. Tabel Benchmark Seluruh Arsitektur Model
# ------------------------------------------------------------------------------
bench_table <- data.table(
  Model_Architecture = c(
    "Baseline XGBoost (EXP_001)",
    "Unselected 46-FE GBDT (EXP_003)",
    "Transductive Pseudo-Label (EXP_010)",
    "Soft Manifold Distillation (EXP_011)",
    "M1: LightGBM Curated (EXP_014)",
    "M2: XGBoost Curated (EXP_014)",
    "M3: CatBoost Curated (EXP_014)",
    "M4: ExtraTrees Curated (EXP_014)",
    "M5: Super-Ensemble Simplex Blend (EXP_014)",
    "M6: Curated Distillation Student (EXP_014)"
  ),
  Features = c(11, 46, 46, 46, 30, 30, 30, 30, 30, 30),
  OOF_ROC_AUC = c(
    0.76923,
    0.77538,
    0.78124,
    0.78391,
    round(summary_json$auc_lgb, 5),
    round(summary_json$auc_xgb, 5),
    round(summary_json$auc_cat, 5),
    round(summary_json$auc_et, 5),
    round(summary_json$auc_super, 5),
    round(summary_json$auc_student, 5)
  )
)
cat("\n=== BENCHMARK PERBANDINGAN SELURUH ARSITEKTUR ===\n")
print(bench_table)

# ------------------------------------------------------------------------------
# 5. Penyimpanan Artefak Parquet Resmi (100% Parquet | Zero CSV)
# ------------------------------------------------------------------------------
test_th_vtx <- quantile(test_student, 1.0 - 0.1334)
test_th_val <- quantile(test_student, 1.0 - 0.1286)

oof_dt <- data.table(
  ID          = as.integer(train_dt$ID),
  fold        = as.integer(train_dt$fold),
  Y_true      = y_tr,
  prob_lgb    = round(oof_lgb, 6),
  prob_xgb    = round(oof_xgb, 6),
  prob_cat    = round(oof_cat, 6),
  prob_et     = round(oof_et, 6),
  prob_super  = round(oof_super, 6),
  prob_student= round(oof_student, 6)
)

test_dt_out <- data.table(
  ID          = as.integer(test_dt$ID),
  prob_super  = round(test_super, 6),
  prob_student= round(test_student, 6),
  Y_vertex1334= as.integer(test_student >= test_th_vtx),
  Y_valley    = as.integer(test_student >= test_th_val)
)

sub_vtx1334 <- data.table(ID = as.integer(test_dt$ID), Y = as.integer(test_dt_out$Y_vertex1334))
sub_valley  <- data.table(ID = as.integer(test_dt$ID), Y = as.integer(test_dt_out$Y_valley))

out_dirs <- if (dir.exists("/kaggle/working")) c("/kaggle/working") else c("modeling_script/output")
for (od in unique(out_dirs)) {
  write_pq(bench_table,   file.path(od, "exp_014_benchmark_report.parquet"))
  write_pq(metrics_table, file.path(od, "exp_014_metrics_table.parquet"))
  write_pq(oof_dt,        file.path(od, "oof_predictions_exp_014.parquet"))
  write_pq(test_dt_out,   file.path(od, "test_probabilities_exp_014.parquet"))
  write_pq(sub_vtx1334,   file.path(od, "submission_exp_014_candidate_vertex1334.parquet"))
  write_pq(sub_valley,    file.path(od, "submission_exp_014_candidate_valley.parquet"))
}

t_end <- Sys.time()
cat(sprintf("\n[SELESAI EXP_014] Eksekusi sukses dalam %.2f detik!\n", as.numeric(difftime(t_end, t_start, units = "secs"))))
cat("[OK] Seluruh artefak Parquet EXP_014 berhasil disimpan di disk!\n")
cat("======================================================================\n")
