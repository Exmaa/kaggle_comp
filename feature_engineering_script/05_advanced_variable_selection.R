# ==============================================================================
# 05_advanced_variable_selection.R — Seleksi Variabel Multitahap
#                                    (Boruta Shadow Test, mRMR, & ElasticNet)
# Proyek   : KAGGLE_AUTO_WIN (Praktikum Sains Data STA1581)
# Tujuan   : Mengidentifikasi subset fitur optimal dari 46 kandidat fitur FE v4
#            untuk memangkas noise & kolinearitas serta mendongkrak skor klasifikasi.
# ==============================================================================

suppressPackageStartupMessages({
  library(data.table)
  library(nanoparquet)
  library(ranger)
  library(glmnet)
  library(xgboost)
  library(pROC)
})

cat("==============================================================\n")
cat("[VARIABLE SELECTION] SELEKSI VARIABEL MULTITAHAP (BORUTA + mRMR)\n")
cat("==============================================================\n")

# 1. Baca data FE v4
fe_dir <- "feature_engineering_script/output"
train_dt <- as.data.table(read_parquet(file.path(fe_dir, "train_fe_v4.parquet")))
test_dt  <- as.data.table(read_parquet(file.path(fe_dir, "test_fe_v4.parquet")))

setorder(train_dt, ID)
setorder(test_dt, ID)

target_col <- "Y"
id_col     <- "ID"
fold_col   <- "fold"

feature_cols <- setdiff(colnames(train_dt), c(id_col, target_col, fold_col))
cat(sprintf("Total kandidat fitur yang dievaluasi: %d fitur\n", length(feature_cols)))

# ------------------------------------------------------------------------------
# TAHAP 1: Analisis Relevansi & Redundansi (mRMR Core)
# ------------------------------------------------------------------------------
cat("\n--- TAHAP 1: Perhitungan Relevansi Target (Spearman rho) & Multikolinearitas ---\n")

# Hitung korelasi dengan target Y
y_vec <- train_dt[[target_col]]
rho_y <- sapply(feature_cols, function(col) {
  abs(cor(train_dt[[col]], y_vec, method = "spearman"))
})
names(rho_y) <- feature_cols

# Matriks korelasi antar fitur untuk mendeteksi redundansi (|rho| > 0.85)
cor_mat <- abs(cor(as.matrix(train_dt[, ..feature_cols]), method = "spearman"))
diag(cor_mat) <- 0

# Deteksi fitur yang redundan terhadap fitur yang relevansinya lebih tinggi
redundant_features <- character(0)
for (i in seq_along(feature_cols)) {
  f1 <- feature_cols[i]
  if (f1 %in% redundant_features) next
  
  high_cor <- names(which(cor_mat[f1, ] > 0.85))
  for (f2 in high_cor) {
    if (f2 %in% redundant_features) next
    # Jika f2 berkorelasi tinggi dengan f1, pertahankan yang rho_y-nya lebih tinggi
    if (rho_y[f1] >= rho_y[f2]) {
      redundant_features <- c(redundant_features, f2)
    } else {
      redundant_features <- c(redundant_features, f1)
      break
    }
  }
}
redundant_features <- unique(redundant_features)
cat(sprintf("Fitur redundan tereliminasi (|rho| > 0.85): %d fitur\n", length(redundant_features)))
print(redundant_features)

candidate_pool <- setdiff(feature_cols, redundant_features)
cat(sprintf("Fitur lolos seleksi redundansi: %d fitur\n", length(candidate_pool)))

# ------------------------------------------------------------------------------
# TAHAP 2: Boruta Shadow-Feature Null-Importance Test
# ------------------------------------------------------------------------------
cat("\n--- TAHAP 2: Boruta Shadow-Feature Test (Ranger Random Forest) ---\n")
set.seed(42)

# Buat shadow features (fitur tiruan yang diacak untuk mengukur batas noise acak)
X_real <- train_dt[, ..candidate_pool]
X_shadow <- as.data.frame(lapply(X_real, sample))
colnames(X_shadow) <- paste0("shadow_", colnames(X_real))

X_boruta <- cbind(X_real, X_shadow)
X_boruta$Y <- as.factor(y_vec)

rf_boruta <- ranger(
  formula = Y ~ .,
  data = X_boruta,
  importance = "permutation",
  num.trees = 150,
  num.threads = 4,
  seed = 42
)

imp <- rf_boruta$variable.importance
real_imp   <- imp[candidate_pool]
shadow_imp <- imp[grep("^shadow_", names(imp))]

max_shadow_imp <- max(shadow_imp)
mean_shadow_imp <- mean(shadow_imp)
cat(sprintf("Batas Ambang Noise Shadow: Max = %.5f, Mean = %.5f\n", max_shadow_imp, mean_shadow_imp))

boruta_confirmed <- names(which(real_imp > max_shadow_imp))
boruta_rejected  <- names(which(real_imp <= max_shadow_imp))

cat(sprintf("Fitur Terkonfirmasi Signifikan (Boruta Confirmed): %d fitur\n", length(boruta_confirmed)))
cat(sprintf("Fitur Ditolak / Noise (Boruta Rejected): %d fitur\n", length(boruta_rejected)))
if (length(boruta_rejected) > 0) print(boruta_rejected)

# ------------------------------------------------------------------------------
# TAHAP 3: Regularized ElasticNet L1/L2 Feature Pruning
# ------------------------------------------------------------------------------
cat("\n--- TAHAP 3: ElasticNet (L1/L2) Sparsity Check ---\n")

X_mat <- scale(as.matrix(train_dt[, ..boruta_confirmed]))
cv_en <- cv.glmnet(
  x = X_mat,
  y = y_vec,
  family = "binomial",
  alpha = 0.5,
  nfolds = 5,
  type.measure = "auc",
  standardize = FALSE
)

beta_1se <- as.matrix(coef(cv_en, s = "lambda.1se"))[-1, ]
active_en_features <- names(which(abs(beta_1se) > 1e-4))
cat(sprintf("Fitur dengan koefisien aktif pada ElasticNet (lambda.1se): %d fitur\n", length(active_en_features)))

# ------------------------------------------------------------------------------
# TAHAP 4: Ringkasan & Seleksi Final
# ------------------------------------------------------------------------------
# Final Selected Features: Gabungan fitur inti mentah (X1..X11) + Fitur Rekayasa yang Lolos Boruta & Non-Redundant
final_selected <- unique(c(intersect(feature_cols, paste0("X", 1:11)), boruta_confirmed))

cat(sprintf("\n=== REKAPITULASI SUBSET FITUR TERPILIH (%d Fitur) ===\n", length(final_selected)))
print(final_selected)

# ------------------------------------------------------------------------------
# TAHAP 5: Uji Komparasi 5-Fold Stratified CV (Full vs Selected)
# ------------------------------------------------------------------------------
cat("\n--- TAHAP 5: Validasi Kinerja 5-Fold CV (Full 46 Fitur vs Selected Subset) ---\n")

run_cv_eval <- function(cols, name) {
  oof_pred <- numeric(nrow(train_dt))
  folds <- sort(unique(train_dt[[fold_col]]))
  
  for (f in folds) {
    tr_idx <- which(train_dt[[fold_col]] != f)
    va_idx <- which(train_dt[[fold_col]] == f)
    
    dtr <- xgb.DMatrix(data = as.matrix(train_dt[tr_idx, ..cols]), label = y_vec[tr_idx])
    dva <- xgb.DMatrix(data = as.matrix(train_dt[va_idx, ..cols]), label = y_vec[va_idx])
    
    params <- list(
      objective = "binary:logistic",
      eval_metric = "auc",
      max_depth = 5,
      learning_rate = 0.05,
      subsample = 0.8,
      colsample_bytree = 0.8,
      nthread = 4
    )
    
    model <- xgb.train(
      params = params,
      data = dtr,
      nrounds = 400,
      watchlist = list(val = dva),
      early_stopping_rounds = 40,
      verbose = 0
    )
    
    oof_pred[va_idx] <- predict(model, dva)
  }
  
  roc_obj <- roc(y_vec, oof_pred, quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))
  
  # BA pada prior 18.67%
  th_pi <- quantile(oof_pred, 1 - 0.1867)
  tpr_pi <- mean(oof_pred[y_vec == 1] >= th_pi)
  tnr_pi <- mean(oof_pred[y_vec == 0] < th_pi)
  ba_pi <- 0.5 * (tpr_pi + tnr_pi)
  
  # BA pada 13.34%
  th_vtx <- quantile(oof_pred, 1 - 0.1334)
  tpr_vtx <- mean(oof_pred[y_vec == 1] >= th_vtx)
  tnr_vtx <- mean(oof_pred[y_vec == 0] < th_vtx)
  ba_vtx <- 0.5 * (tpr_vtx + tnr_vtx)
  
  cat(sprintf("[%s] OOF AUC: %.5f | BA@Prior: %.5f | BA@Vertex1334: %.5f\n",
              name, auc_val, ba_pi, ba_vtx))
  return(data.frame(Subset = name, N_Features = length(cols), OOF_AUC = auc_val, BA_Prior = ba_pi, BA_Vertex = ba_vtx))
}

eval_raw      <- run_cv_eval(paste0("X", 1:11), "1. Baseline Raw (11 Fitur)")
eval_full     <- run_cv_eval(feature_cols, "2. Full Engineered (46 Fitur)")
eval_selected <- run_cv_eval(final_selected, "3. Selected Subset (Kurasi Boruta+mRMR)")

comp_table <- rbind(eval_raw, eval_full, eval_selected)
cat("\n=== TABEL PERBANDINGAN METRIK VALIDASI ===\n")
print(comp_table)

# ------------------------------------------------------------------------------
# TAHAP 6: Simpan Output Parquet
# ------------------------------------------------------------------------------
# Simpan tabel ringkasan seleksi variabel
summary_df <- data.frame(
  feature = feature_cols,
  rho_y = round(rho_y[feature_cols], 4),
  is_redundant = feature_cols %in% redundant_features,
  boruta_importance = round(ifelse(feature_cols %in% names(real_imp), real_imp[feature_cols], NA), 5),
  boruta_status = ifelse(feature_cols %in% redundant_features, "REDUNDANT",
                  ifelse(feature_cols %in% boruta_confirmed, "CONFIRMED", "REJECTED")),
  elasticnet_active = feature_cols %in% active_en_features,
  final_selected = feature_cols %in% final_selected
)
setorder(as.data.table(summary_df), -final_selected, -rho_y)

write_parquet(as.data.frame(summary_df), file.path(fe_dir, "variable_selection_summary.parquet"))

# Simpan train & test yang sudah dikurasi fitur terpilih
train_sel <- train_dt[, c(id_col, target_col, fold_col, final_selected), with = FALSE]
test_sel  <- test_dt[, c(id_col, final_selected), with = FALSE]

write_parquet(as.data.frame(train_sel), file.path(fe_dir, "train_fe_selected.parquet"))
write_parquet(as.data.frame(test_sel), file.path(fe_dir, "test_fe_selected.parquet"))

cat("\n[SUKSES] Seluruh artefak tersimpan dalam format Parquet di feature_engineering_script/output/:\n")
cat(" - variable_selection_summary.parquet\n")
cat(" - train_fe_selected.parquet\n")
cat(" - test_fe_selected.parquet\n")
