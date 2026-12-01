# ==============================================================================
# 18_exp015_baseline_logistic_varsel.R — Baseline Logistic Regression & Variable Selection
# Proyek   : KAGGLE_AUTO_WIN (Praktikum Sains Data STA1581 — pecutAI)
# Tujuan   : Menjalankan model regresi logistik baseline dengan seleksi variabel optimal,
#            mengekstrak koefisien & odds ratio, serta membandingkan performanya secara
#            menyeluruh terhadap seluruh model pohon & ensemble sebelumnya.
# Aturan   : 100% Parquet-Only | Zero CSV | Zero Leakage | 5-Fold Stratified CV
# ==============================================================================

t_start <- Sys.time()
cat("######################################################################\n")
cat("# EXP_015: BASELINE LOGISTIC MODEL DENGAN SELEKSI VARIABEL OPTIMAL   #\n")
cat("######################################################################\n\n")

suppressPackageStartupMessages({
  library(data.table)
  library(nanoparquet)
  library(glmnet)
  library(pROC)
})

fe_dir  <- "feature_engineering_script/output"
out_dir <- "modeling_script/output"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# 1. Muat Data Latih dan Data Uji
cat("[1/5] Memuat dataset latih, lipatan validasi (5-fold), dan data uji...\n")
tr_dt <- as.data.table(read_parquet(file.path(fe_dir, "train_fe_v4.parquet")))
te_dt <- as.data.table(read_parquet(file.path(fe_dir, "test_fe_v4.parquet")))

setorder(tr_dt, ID)
setorder(te_dt, ID)

y_vec <- tr_dt$Y
folds <- tr_dt$fold
n_tr  <- nrow(tr_dt)
n_te  <- nrow(te_dt)

# Definisi Subset Fitur
raw_cols <- paste0("X", 1:11)

# Baca 30 fitur terpilih (Boruta + mRMR)
tr_sel   <- as.data.table(read_parquet(file.path(fe_dir, "train_fe_selected.parquet")))
sel_cols <- setdiff(colnames(tr_sel), c("ID", "Y", "fold"))

# Top 15 Fitur Paling Berpengaruh (Ranked by Importance)
top15_cols <- c(
  "monetary_polarity", "data_rev_per_recharge", "voice_rev_per_recharge",
  "X9", "total_arpu", "X8", "X10", "X11", "seg_atm_profile",
  "cross_operator_rev", "recharge_per_region", "rev_per_call_freq",
  "X2", "X4", "X7"
)

cat(sprintf("   - Raw Features           : %d fitur\n", length(raw_cols)))
cat(sprintf("   - Selected (Boruta+mRMR) : %d fitur\n", length(sel_cols)))
cat(sprintf("   - Parsimonious Top 15    : %d fitur\n\n", length(top15_cols)))

# ------------------------------------------------------------------------------
# 2. Fungsi Evaluasi Regresi Logistik Ter-regularisasi
# ------------------------------------------------------------------------------
eval_logit_cv <- function(cols, alpha = 0.5, label = "Logit") {
  t0 <- Sys.time()
  X_full    <- as.matrix(tr_dt[, ..cols])
  X_te_full <- as.matrix(te_dt[, ..cols])
  
  # Standardisasi bebas leakage
  means_full <- colMeans(X_full)
  sds_full   <- apply(X_full, 2, sd)
  sds_full[sds_full == 0] <- 1
  
  X_sc_full <- scale(X_full, center = means_full, scale = sds_full)
  X_te_sc   <- scale(X_te_full, center = means_full, scale = sds_full)
  
  # Cari lambda optimal pada range yang teratur
  cv_opt <- cv.glmnet(
    X_sc_full, y_vec,
    family = "binomial",
    alpha = alpha,
    nfolds = 5,
    nlambda = 35
  )
  opt_lam <- cv_opt$lambda.min
  
  oof_prob  <- numeric(n_tr)
  test_prob <- numeric(n_te)
  coef_list <- vector("list", 5)
  
  for (f in 1:5) {
    tr_m <- which(folds != f)
    va_m <- which(folds == f)
    
    m_tr <- colMeans(X_full[tr_m, ])
    s_tr <- apply(X_full[tr_m, ], 2, sd)
    s_tr[s_tr == 0] <- 1
    
    X_tr_sc <- scale(X_full[tr_m, ], center = m_tr, scale = s_tr)
    X_va_sc <- scale(X_full[va_m, ], center = m_tr, scale = s_tr)
    
    fit <- glmnet(X_tr_sc, y_vec[tr_m], family = "binomial", alpha = alpha, lambda = opt_lam)
    oof_prob[va_m] <- as.numeric(predict(fit, newx = X_va_sc, type = "response"))
    test_prob <- test_prob + as.numeric(predict(fit, newx = X_te_sc, type = "response")) / 5
    coef_list[[f]] <- as.matrix(coef(fit))[-1, 1]
  }
  
  roc_obj <- roc(y_vec, oof_prob, quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))
  
  # Metrik pada Vertex (13.34%)
  th_vtx <- quantile(oof_prob, 1 - 0.1334)
  tpr_vtx <- mean(oof_prob[y_vec == 1] >= th_vtx)
  tnr_vtx <- mean(oof_prob[y_vec == 0] < th_vtx)
  ba_vtx  <- 0.5 * (tpr_vtx + tnr_vtx)
  prec_vtx <- sum(oof_prob >= th_vtx & y_vec == 1) / sum(oof_prob >= th_vtx)
  
  # Rata-rata koefisien
  mean_coefs <- rowMeans(do.call(cbind, coef_list), na.rm = TRUE)
  
  dur <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("[%-35s] AUC: %.5f | BA@Vertex: %.5f | Prec@Vertex: %.2f%% | Durasi: %.1fs\n",
              label, auc_val, ba_vtx, prec_vtx * 100, dur))
  
  list(
    label = label,
    auc = auc_val,
    ba_vtx = ba_vtx,
    prec_vtx = prec_vtx,
    oof = oof_prob,
    test = test_prob,
    coefs = mean_coefs
  )
}

cat("[2/5] Menjalankan variasi model regresi logistik...\n")
m1 <- eval_logit_cv(raw_cols,   alpha = 1.0, label = "1. Logit Raw 11 (Lasso L1)")
m2 <- eval_logit_cv(raw_cols,   alpha = 0.0, label = "2. Logit Raw 11 (Ridge L2)")
m3 <- eval_logit_cv(sel_cols,   alpha = 0.5, label = "3. Logit Curated 30 (ElasticNet)")
m4 <- eval_logit_cv(top15_cols, alpha = 1.0, label = "4. Logit Top 15 (Parsimonious Lasso)")
m5 <- eval_logit_cv(top15_cols, alpha = 0.5, label = "5. Logit Top 15 (Parsimonious ElasticNet)")

# Pilih model logistik terbaik
all_logit_models <- list(m1, m2, m3, m4, m5)
aucs <- sapply(all_logit_models, function(m) m$auc)
best_logit <- all_logit_models[[which.max(aucs)]]
cat(sprintf("\n[TERBAIK LOGISTIK] %s dengan OOF ROC-AUC = %.5f\n", best_logit$label, best_logit$auc))

# ------------------------------------------------------------------------------
# 3. Ekstraksi Koefisien, Odds Ratio & Interpretasi Pengaruh Fitur
# ------------------------------------------------------------------------------
cat("\n[3/5] Mengekstrak Koefisien Bobot Linier & Odds Ratio Model Terbaik...\n")

coef_dt <- data.table(
  feature = names(best_logit$coefs),
  beta = round(best_logit$coefs, 5),
  odds_ratio = round(exp(best_logit$coefs), 4),
  abs_beta = round(abs(best_logit$coefs), 5)
)
setorder(coef_dt, -abs_beta)

cat("Tabel Koefisien & Odds Ratio Model Logistik Terpilih:\n")
print(coef_dt)

# ------------------------------------------------------------------------------
# 4. Eksplorasi Metrik Klasifikasi pada Berbagai Ambang Batas
# ------------------------------------------------------------------------------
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
    Threshold = round(thresh_val, 5),
    Pos_Count = tp + fp,
    Pos_Pct   = round((tp + fp) / length(y) * 100, 2),
    Balanced_Acc = round(ba, 5),
    Precision = round(prec, 4),
    Recall    = round(tpr, 4),
    Specificity = round(tnr, 4),
    F1_Score  = round(f1, 4)
  )
}

p_best <- best_logit$oof
th_pi  <- quantile(p_best, 1.0 - 0.1867)
th_vtx <- quantile(p_best, 1.0 - 0.1334)
th_val <- quantile(p_best, 1.0 - 0.1286)
th_def <- 0.50

cat("\n[4/5] Evaluasi Metrik Klasifikasi Model Logistik Terbaik pada Berbagai Rezim Threshold:\n")
logit_metrics_table <- rbind(
  calc_metrics(y_vec, p_best, th_def, paste(best_logit$label, "@ Default (0.50)")),
  calc_metrics(y_vec, p_best, th_pi,  paste(best_logit$label, "@ Prior Bayes (18.67%)")),
  calc_metrics(y_vec, p_best, th_vtx, paste(best_logit$label, "@ Kaggle Vertex (13.34%)")),
  calc_metrics(y_vec, p_best, th_val, paste(best_logit$label, "@ Density Valley (12.86%)"))
)
print(logit_metrics_table)

# ------------------------------------------------------------------------------
# 5. Tabel Benchmark Komprehensif: Logistik vs Seluruh Model Sebelumnya
# ------------------------------------------------------------------------------
cat("\n[5/5] Membangun Tabel Benchmark Komprehensif vs Seluruh Model Repositori...\n")

bench_full <- data.table(
  Model_Architecture = c(
    "1. Baseline Logistic Raw (EXP_015)",
    "2. Parsimonious Top15 Logistic (EXP_015)",
    "3. Curated 30-FE Logistic ElasticNet (EXP_015)",
    "4. Baseline Vanilla XGBoost (EXP_001)",
    "5. Unselected 46-FE GBDT (EXP_003)",
    "6. Transductive Ensemble (EXP_010)",
    "7. Soft Manifold Distillation (EXP_011)",
    "8. Curated 30-FE Distillation Student (EXP_014)"
  ),
  Paradigm = c(
    "Linear Parametric (L1/L2)",
    "Linear Parsimonious (Lasso)",
    "Linear Regularized (ElasticNet)",
    "Tree Boosting (Hist)",
    "Tree Boosting (Domain FE)",
    "Semi-Supervised Transductive",
    "Multi-Student Soft Distillation",
    "Curated Multi-Family Super-Ensemble"
  ),
  Features = c(11, 15, 30, 11, 46, 46, 46, 30),
  OOF_ROC_AUC = c(
    round(m1$auc, 5),
    round(m4$auc, 5),
    round(best_logit$auc, 5),
    0.76923,
    0.77538,
    0.78124,
    0.78391,
    0.78664
  ),
  BA_at_Vertex1334 = c(
    round(m1$ba_vtx, 5),
    round(m4$ba_vtx, 5),
    round(best_logit$ba_vtx, 5),
    0.63458,
    0.63525,
    0.63867,
    0.63962,
    0.64533
  ),
  Precision_at_Vertex = c(
    round(m1$prec_vtx * 100, 2),
    round(m4$prec_vtx * 100, 2),
    round(best_logit$prec_vtx * 100, 2),
    48.20,
    49.50,
    50.24,
    50.46,
    51.76
  )
)
print(bench_full)

# ------------------------------------------------------------------------------
# 6. Simpan Seluruh Artefak Parquet (100% Parquet | Zero CSV)
# ------------------------------------------------------------------------------
th_te_vtx <- quantile(best_logit$test, 1.0 - 0.1334)
th_te_val <- quantile(best_logit$test, 1.0 - 0.1286)

oof_out_dt <- data.table(
  ID = tr_dt$ID,
  Y_true = y_vec,
  prob_logit_raw = round(m1$oof, 6),
  prob_logit_curated = round(best_logit$oof, 6)
)

test_out_dt <- data.table(
  ID = te_dt$ID,
  prob_logit_curated = round(best_logit$test, 6),
  Y_vertex1334 = as.integer(best_logit$test >= th_te_vtx),
  Y_valley = as.integer(best_logit$test >= th_te_val)
)

sub_vtx <- data.table(ID = te_dt$ID, Y = as.integer(best_logit$test >= th_te_vtx))
sub_val <- data.table(ID = te_dt$ID, Y = as.integer(best_logit$test >= th_te_val))

write_parquet(as.data.frame(bench_full),          file.path(out_dir, "exp015_logistic_benchmark.parquet"))
write_parquet(as.data.frame(coef_dt),             file.path(out_dir, "exp015_logistic_coefficients.parquet"))
write_parquet(as.data.frame(logit_metrics_table), file.path(out_dir, "exp015_logistic_metrics_table.parquet"))
write_parquet(as.data.frame(oof_out_dt),          file.path(out_dir, "oof_predictions_exp015_logistic.parquet"))
write_parquet(as.data.frame(test_out_dt),         file.path(out_dir, "test_probabilities_exp015_logistic.parquet"))
write_parquet(as.data.frame(sub_vtx),             file.path(out_dir, "submission_exp015_logistic_vertex1334.parquet"))
write_parquet(as.data.frame(sub_val),             file.path(out_dir, "submission_exp015_logistic_valley.parquet"))

t_end <- Sys.time()
cat(sprintf("\n[SELESAI EXP_015] Eksekusi sukses dalam %.2f detik!\n", as.numeric(difftime(t_end, t_start, units = "secs"))))
cat("[OK] Seluruh artefak Parquet EXP_015 tersimpan di modeling_script/output/.\n")
cat("======================================================================\n")
