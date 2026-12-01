#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_029 (PRD v12.0, Kaggle Cloud Non-Sub, 0 Quota):
#           Unified 5-Paradigm Analytical-Statistical-ML Engine
#   1. Transductive 50,000-Row Unsupervised Geometry (X1..X9 ONLY: GMM K=6,12
#      Posteriors + Entropy + Robust Mahalanobis Distance — 0 Target Leakage!)
#   2. Confident Learning Denoising (Downweight Top 5% High-Loss Train Noise)
#   3. Born-Again Self-Distillation (y_soft = 0.72*y + 0.28*p_OOF_Teacher)
#   4. 10-Fold 7-Family Smooth Zoo (CB6, CB7, LGB31, LGB55, XGB6, ET, Spline-GAM,
#      RankGauss-MLP) on Block 1A, Block 1B Core, & Block 2 Smooth 2D Surface!
#   5. In-Fold Platt/Temperature Logit Calibration per Family (OOF Brier/ECE)
# ==============================================================================
import glob
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier

T0 = time.time()
SEED = 1581
np.random.seed(SEED)

all_files = [f for f in glob.glob("/kaggle/input/**/*", recursive=True) if os.path.isfile(f)]
tr_files = [f for f in all_files if "train" in os.path.basename(f).lower() and (f.endswith(".csv") or f.endswith(".parquet"))]
te_files = [f for f in all_files if "test" in os.path.basename(f).lower() and (f.endswith(".csv") or f.endswith(".parquet"))]
tr = pd.read_csv(tr_files[0]) if tr_files[0].endswith(".csv") else pd.read_parquet(tr_files[0])
te = pd.read_csv(te_files[0]) if te_files[0].endswith(".csv") else pd.read_parquet(te_files[0])
tr = tr.sort_values("ID").reset_index(drop=True)
te = te.sort_values("ID").reset_index(drop=True)
y_tr = tr["Y"].astype(int).values
N_tr, N_te = len(tr), len(te)
print(f"[DATA] Train={tr.shape} (pos={y_tr.mean():.4f}), Test={te.shape}")

def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))

# ==============================================================================
# MODULE 1: TRANSDUCTIVE 50,000-ROW UNSUPERVISED GEOMETRY (X1..X9 ONLY!)
# ==============================================================================
print("\n[MODULE 1] Building 50,000-Row Unsupervised Geometry on X1..X9 ONLY (Zero Leakage)")
c9 = [f"X{i}" for i in range(1, 10)]
X50_raw = np.vstack([tr[c9].values.astype(np.float64), te[c9].values.astype(np.float64)])
qt50 = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)
X50_rg = qt50.fit_transform(X50_raw)

gmm6 = GaussianMixture(n_components=6, covariance_type="full", max_iter=150, random_state=SEED)
gmm6.fit(X50_rg)
p_gmm6 = gmm6.predict_proba(X50_rg)
ll_gmm6 = gmm6.score_samples(X50_rg)[:, None]
ent_gmm6 = -np.sum(p_gmm6 * np.log(np.clip(p_gmm6, 1e-8, 1.0)), axis=1, keepdims=True)

gmm12 = GaussianMixture(n_components=12, covariance_type="diag", max_iter=150, random_state=SEED+1)
gmm12.fit(X50_rg)
ll_gmm12 = gmm12.score_samples(X50_rg)[:, None]

# Robust Mahalanobis distance in RankGauss space
cov50 = np.cov(X50_rg, rowvar=False) + 1e-4 * np.eye(9)
inv_cov = np.linalg.inv(cov50)
diff50 = X50_rg - X50_rg.mean(0)
mahal50 = np.sqrt(np.maximum(0.0, np.sum((diff50 @ inv_cov) * diff50, axis=1)))[:, None]

geo50 = np.hstack([p_gmm6, ll_gmm6, ent_gmm6, ll_gmm12, mahal50]).astype(np.float32)
geo_cols = [f"gmm6_p{i}" for i in range(6)] + ["gmm6_ll", "gmm6_ent", "gmm12_ll", "mahal_50k"]
geo_tr = pd.DataFrame(geo50[:N_tr], columns=geo_cols)
geo_te = pd.DataFrame(geo50[N_tr:], columns=geo_cols)
print(f"  Built {len(geo_cols)} unsupervised 50k geometry features in {time.time()-T0:.1f}s")

def fe_block1a(df_in, geo_df):
    d = df_in[c9].copy()
    d["is_x8_zero"]   = (d["X8"] <= 0).astype(np.float32)
    d["is_x9_zero"]   = (d["X9"] <= 0).astype(np.float32)
    d["is_x5_one"]    = (d["X5"] >= 0.9999).astype(np.float32)
    d["is_x7_one"]    = (d["X7"] >= 0.9999).astype(np.float32)
    d["is_x4_zero"]   = (d["X4"] <= 0).astype(np.float32)
    d["is_x1_zero"]   = (d["X1"] <= 0).astype(np.float32)
    d["is_x6_zero"]   = (d["X6"] <= 0).astype(np.float32)
    d["x5_clean"]     = d["X5"] * (1.0 - d["is_x5_one"])
    d["x7_clean"]     = d["X7"] * (1.0 - d["is_x7_one"])
    d["log_1m_x5"]    = np.log1p(np.clip(1.0 - d["X5"], 0, None))
    d["log_1m_x7"]    = np.log1p(np.clip(1.0 - d["X7"], 0, None))
    d["x5_dist85_sq"] = (d["X5"] - 0.85) ** 2
    d["x7_dist85_sq"] = (d["X7"] - 0.85) ** 2
    d["x8_per_x9"]    = d["X8"] / (d["X9"] + 1.0)
    d["x2_per_x1"]    = d["X2"] / (d["X1"] + 1.0)
    d["x2_per_x3"]    = d["X2"] / (d["X3"] + 1.0)
    d["x6_per_x2"]    = d["X6"] / (d["X2"] + 1.0)
    d["x6_per_x9"]    = d["X6"] / (d["X9"] + 1.0)
    d["x9_per_x2"]    = d["X9"] / (d["X2"] + 1.0)
    d["x3_per_x1"]    = d["X3"] / (d["X1"] + 1.0)
    d["x4_x5"]        = d["X4"] * d["X5"]
    d["x5_x7"]        = d["X5"] * d["X7"]
    d["x4_x7"]        = d["X4"] * d["X7"]
    for c in ("X1", "X2", "X3", "X6", "X8", "X9"):
        d[f"sqrt_{c}"] = np.sqrt(np.clip(d[c], 0, None))
    return pd.concat([d.reset_index(drop=True), geo_df.reset_index(drop=True)], axis=1)

def fe_block1b(df_in):
    d = df_in[["X5", "X7", "X8", "X9"]].copy()
    d["is_x8_zero"]   = (d["X8"] <= 0).astype(np.float32)
    d["is_x9_zero"]   = (d["X9"] <= 0).astype(np.float32)
    d["is_x5_one"]    = (d["X5"] >= 0.9999).astype(np.float32)
    d["is_x7_one"]    = (d["X7"] >= 0.9999).astype(np.float32)
    d["x5_clean"]     = d["X5"] * (1.0 - d["is_x5_one"])
    d["x7_clean"]     = d["X7"] * (1.0 - d["is_x7_one"])
    d["log_1m_x5"]    = np.log1p(np.clip(1.0 - d["X5"], 0, None))
    d["log_1m_x7"]    = np.log1p(np.clip(1.0 - d["X7"], 0, None))
    d["x5_dist85_sq"] = (d["X5"] - 0.85) ** 2
    d["x7_dist85_sq"] = (d["X7"] - 0.85) ** 2
    d["x8_per_x9"]    = d["X8"] / (d["X9"] + 1.0)
    d["x5_x7"]        = d["X5"] * d["X7"]
    d["sqrt_X8"]      = np.sqrt(np.clip(d["X8"], 0, None))
    d["sqrt_X9"]      = np.sqrt(np.clip(d["X9"], 0, None))
    return d

def fe_block2(df_in):
    d = df_in[["X10", "X11"]].copy()
    d["sqrt_x10"]    = np.sqrt(np.clip(d["X10"], 0, None))
    d["sqrt_x11"]    = np.sqrt(np.clip(d["X11"], 0, None))
    d["log_x10"]     = np.log1p(np.clip(d["X10"], 0, None))
    d["log_x11"]     = np.log1p(np.clip(d["X11"], 0, None))
    d["x10_per_x11"] = d["X10"] / (d["X11"] + 1.0)
    d["x10_x11"]     = d["X10"] * d["X11"]
    return d

Xtr_1a, Xte_1a = fe_block1a(tr, geo_tr), fe_block1a(te, geo_te)
Xtr_1b, Xte_1b = fe_block1b(tr), fe_block1b(te)
Xtr_2,  Xte_2  = fe_block2(tr),  fe_block2(te)

N_FOLDS = 10
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(Xtr_1a, y_tr))

# ==============================================================================
# MODULE 2: GEN-1 TEACHER OOF + CONFIDENT LEARNING WEIGHTS & SOFT TARGETS
# ==============================================================================
print("\n[MODULE 2] Gen-1 Teacher OOF (10-Fold LGBM+CB) -> Confident Learning + Soft Targets")
p_t1_oof = np.zeros(N_tr)
p_t1_b2_oof = np.zeros(N_tr)
for fold, (ti, vi) in enumerate(folds):
    Xt, yt, Xv, yv = Xtr_1a.iloc[ti], y_tr[ti], Xtr_1a.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=550, learning_rate=0.035, num_leaves=31, subsample=0.8, colsample_bytree=0.75, min_child_samples=45, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    mc = CatBoostClassifier(iterations=650, learning_rate=0.045, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, allow_writing_files=False, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=45, verbose=False)
    p_t1_oof[vi] = 0.5 * (ml.predict_proba(Xv)[:, 1] + mc.predict_proba(Xv)[:, 1])

    # Gen-1 Teacher for Block 2 (X10, X11)
    ml2 = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.035, num_leaves=15, subsample=0.8, min_child_samples=60, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml2.fit(Xtr_2.iloc[ti], yt, eval_set=[(Xtr_2.iloc[vi], yv)], callbacks=[lgb.early_stopping(35, verbose=False)])
    p_t1_b2_oof[vi] = ml2.predict_proba(Xtr_2.iloc[vi])[:, 1]

print(f"  Gen-1 B1A OOF AUC = {roc_auc_score(y_tr, p_t1_oof):.5f} | Brier = {brier_score_loss(y_tr, p_t1_oof):.5f} ({time.time()-T0:.1f}s)")

# Confident Learning sample weights: soft downweight top 5% highest cross-entropy loss (label noise!)
p_clip = np.clip(p_t1_oof, 1e-5, 1.0 - 1e-5)
row_loss = -(y_tr * np.log(p_clip) + (1.0 - y_tr) * np.log(1.0 - p_clip))
loss_p95 = float(np.quantile(row_loss, 0.95))
sw_cl = np.where(row_loss >= loss_p95, 0.25, 1.0).astype(np.float32)

# Born-Again Soft Targets (lambda = 0.28 smooth distillation)
y_soft_b1 = (0.72 * y_tr + 0.28 * p_t1_oof).astype(np.float32)
y_soft_b2 = (0.75 * y_tr + 0.25 * p_t1_b2_oof).astype(np.float32)
print(f"  Confident Learning: downweighted {(sw_cl < 1.0).sum()} / {N_tr} noisy rows (loss >= {loss_p95:.3f}) to w=0.25")

# ==============================================================================
# MODULE 3: GEN-2 BORN-AGAIN DISTILLED 10-FOLD 7-FAMILY ZOO (BLOCK 1A)
# ==============================================================================
print(f"\n[MODULE 3] Born-Again Distilled 10-Fold 7-Family Zoo on Block 1A (shape={Xtr_1a.shape})")
fams = ("cb6", "cb7", "lgb31", "lgb55", "xgb6", "et", "gam", "mlp")
o1a = {k: np.zeros(N_tr) for k in fams}
p1a = {k: np.zeros(N_te) for k in fams}

for fold, (ti, vi) in enumerate(folds):
    Xt, yst, swt = Xtr_1a.iloc[ti], y_soft_b1[ti], sw_cl[ti]
    Xv, ysv = Xtr_1a.iloc[vi], y_soft_b1[vi]

    # 1. CatBoost Soft-Target RMSE (Brier-Optimal) depth 6
    m = CatBoostRegressor(loss_function="RMSE", iterations=850, learning_rate=0.04, depth=6, l2_leaf_reg=6.0, random_seed=SEED+fold, allow_writing_files=False, verbose=0)
    m.fit(Xt, yst, sample_weight=swt, eval_set=(Xv, ysv), early_stopping_rounds=50, verbose=False)
    o1a["cb6"][vi] = np.clip(m.predict(Xv), 1e-5, 1.0 - 1e-5); p1a["cb6"] += np.clip(m.predict(Xte_1a), 1e-5, 1.0 - 1e-5) / N_FOLDS

    # 2. CatBoost Soft-Target RMSE (Brier-Optimal) depth 7
    m = CatBoostRegressor(loss_function="RMSE", iterations=750, learning_rate=0.035, depth=7, l2_leaf_reg=8.0, random_seed=SEED+100+fold, allow_writing_files=False, verbose=0)
    m.fit(Xt, yst, sample_weight=swt, eval_set=(Xv, ysv), early_stopping_rounds=50, verbose=False)
    o1a["cb7"][vi] = np.clip(m.predict(Xv), 1e-5, 1.0 - 1e-5); p1a["cb7"] += np.clip(m.predict(Xte_1a), 1e-5, 1.0 - 1e-5) / N_FOLDS

    # 3. LightGBM CrossEntropy 31 leaves
    m = lgb.LGBMRegressor(objective="xentropy", n_estimators=750, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.75, min_child_samples=45, reg_lambda=3.0, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    m.fit(Xt, yst, sample_weight=swt, eval_set=[(Xv, ysv)], callbacks=[lgb.early_stopping(45, verbose=False)])
    o1a["lgb31"][vi] = np.clip(m.predict(Xv), 1e-5, 1-1e-5); p1a["lgb31"] += np.clip(m.predict(Xte_1a), 1e-5, 1-1e-5) / N_FOLDS

    # 4. LightGBM CrossEntropy 55 leaves
    m = lgb.LGBMRegressor(objective="xentropy", n_estimators=750, learning_rate=0.025, num_leaves=55, subsample=0.8, colsample_bytree=0.70, min_child_samples=65, reg_lambda=6.0, random_state=SEED+200+fold, n_jobs=-1, verbose=-1)
    m.fit(Xt, yst, sample_weight=swt, eval_set=[(Xv, ysv)], callbacks=[lgb.early_stopping(45, verbose=False)])
    o1a["lgb55"][vi] = np.clip(m.predict(Xv), 1e-5, 1-1e-5); p1a["lgb55"] += np.clip(m.predict(Xte_1a), 1e-5, 1-1e-5) / N_FOLDS

    # 5. XGBoost reg:logistic depth 6
    m = xgb.XGBRegressor(objective="reg:logistic", eval_metric="logloss", n_estimators=750, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.75, min_child_weight=25, reg_lambda=4.0, early_stopping_rounds=45, random_state=SEED+fold, n_jobs=-1)
    m.fit(Xt, yst, sample_weight=swt, eval_set=[(Xv, ysv)], verbose=False)
    o1a["xgb6"][vi] = np.clip(m.predict(Xv), 1e-5, 1-1e-5); p1a["xgb6"] += np.clip(m.predict(Xte_1a), 1e-5, 1-1e-5) / N_FOLDS

    # 6. ExtraTreesRegressor Distilled
    m = ExtraTreesRegressor(n_estimators=220, max_depth=18, min_samples_leaf=8, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    m.fit(Xt, yst, sample_weight=swt)
    o1a["et"][vi] = np.clip(m.predict(Xv), 1e-5, 1-1e-5); p1a["et"] += np.clip(m.predict(Xte_1a), 1e-5, 1-1e-5) / N_FOLDS

    # 7. Semiparametric Penalized Spline-GAM (on RankGauss + raw spikes!)
    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED+fold)
    Xt_q = qt.fit_transform(Xt); Xv_q = qt.transform(Xv); Xte_q = qt.transform(Xte_1a)
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    Xt_sp = sp.fit_transform(Xt_q[:, :15]); Xv_sp = sp.transform(Xv_q[:, :15]); Xte_sp = sp.transform(Xte_q[:, :15])
    Xt_g = np.hstack([Xt_sp, Xt_q[:, 15:]]); Xv_g = np.hstack([Xv_sp, Xv_q[:, 15:]]); Xte_g = np.hstack([Xte_sp, Xte_q[:, 15:]])
    sc_g = StandardScaler()
    Xt_g = sc_g.fit_transform(Xt_g); Xv_g = sc_g.transform(Xv_g); Xte_g = sc_g.transform(Xte_g)
    mg = LogisticRegression(C=0.25, max_iter=300, random_state=SEED+fold)
    mg.fit(Xt_g, y_tr[ti], sample_weight=swt)
    o1a["gam"][vi] = mg.predict_proba(Xv_g)[:, 1]; p1a["gam"] += mg.predict_proba(Xte_g)[:, 1] / N_FOLDS

    # 8. RankGauss MLPRegressor Distilled
    mm = MLPRegressor(hidden_layer_sizes=(96, 48), alpha=2e-2, batch_size=256, max_iter=35, early_stopping=True, n_iter_no_change=5, random_state=SEED+fold)
    mm.fit(Xt_q, yst)
    o1a["mlp"][vi] = np.clip(mm.predict(Xv_q), 1e-4, 1-1e-4); p1a["mlp"] += np.clip(mm.predict(Xte_q), 1e-4, 1-1e-4) / N_FOLDS

oof_df = pd.DataFrame({"ID": tr["ID"].astype(np.int32).values, "Y": y_tr.astype(np.int32)})
tst_df = pd.DataFrame({"ID": te["ID"].astype(np.int32).values})

# ==============================================================================
# MODULE 4: IN-FOLD PLATT / TEMPERATURE CALIBRATION PER FAMILY (TRUE Y_TR!)
# ==============================================================================
print("\n[MODULE 4] In-Fold Platt/Temperature Calibration per Family (Evaluating against TRUE Y_train!)")
def calibrate_oof_test(oof_p, tst_p, y_true):
    lo_oof = logit(oof_p).reshape(-1, 1)
    lo_tst = logit(tst_p).reshape(-1, 1)
    cal_oof = np.zeros(len(oof_p))
    cal_tst = np.zeros(len(tst_p))
    for _, (ti, vi) in enumerate(folds):
        lr = LogisticRegression(C=1e4, max_iter=200)
        lr.fit(lo_oof[ti], y_true[ti])
        cal_oof[vi] = lr.predict_proba(lo_oof[vi])[:, 1]
        cal_tst += lr.predict_proba(lo_tst)[:, 1] / N_FOLDS
    return cal_oof, cal_tst

for k in fams:
    co, ct = calibrate_oof_test(o1a[k], p1a[k], y_tr)
    auc_v = roc_auc_score(y_tr, co)
    br_raw = brier_score_loss(y_tr, o1a[k])
    br_cal = brier_score_loss(y_tr, co)
    ll_cal = log_loss(y_tr, co)
    print(f"  B1A_{k:<5s} | AUC={auc_v:.5f} | Brier: {br_raw:.5f} -> {br_cal:.5f} (Cal) | LogLoss={ll_cal:.5f}")
    oof_df[f"b1a_cal_{k}"] = co.astype(np.float32)
    tst_df[f"b1a_cal_{k}"] = ct.astype(np.float32)

# ==============================================================================
# MODULE 5: BLOCK 1B CORE DISTILLED (X5, X7, X8, X9) & BLOCK 2 SMOOTH 2D SURFACE
# ==============================================================================
print("\n[MODULE 5] Block 1B Core Distilled (X5,X7,X8,X9) & Block 2 Smooth 2D Surface (X10,X11)")
o1b, p1b = np.zeros(N_tr), np.zeros(N_te)
o2_gbdt, p2_gbdt = np.zeros(N_tr), np.zeros(N_te)
o2_spl, p2_spl = np.zeros(N_tr), np.zeros(N_te)

for fold, (ti, vi) in enumerate(folds):
    # Block 1B Core Distilled
    Xt, yst, swt, Xv, ysv = Xtr_1b.iloc[ti], y_soft_b1[ti], sw_cl[ti], Xtr_1b.iloc[vi], y_soft_b1[vi]
    mc = CatBoostRegressor(loss_function="RMSE", iterations=700, learning_rate=0.04, depth=6, l2_leaf_reg=6.0, random_seed=SEED+fold, allow_writing_files=False, verbose=0)
    mc.fit(Xt, yst, sample_weight=swt, eval_set=(Xv, ysv), early_stopping_rounds=45, verbose=False)
    ml = lgb.LGBMRegressor(objective="xentropy", n_estimators=650, learning_rate=0.03, num_leaves=31, subsample=0.8, min_child_samples=45, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yst, sample_weight=swt, eval_set=[(Xv, ysv)], callbacks=[lgb.early_stopping(45, verbose=False)])
    mx = xgb.XGBRegressor(objective="reg:logistic", eval_metric="logloss", n_estimators=650, learning_rate=0.03, max_depth=6, subsample=0.8, min_child_weight=25, early_stopping_rounds=45, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yst, sample_weight=swt, eval_set=[(Xv, ysv)], verbose=False)
    me = ExtraTreesRegressor(n_estimators=200, max_depth=16, min_samples_leaf=10, random_state=SEED+fold, n_jobs=-1)
    me.fit(Xt, yst, sample_weight=swt)
    o1b[vi] = 0.30*np.clip(mc.predict(Xv),1e-5,1-1e-5) + 0.25*np.clip(ml.predict(Xv),1e-5,1-1e-5) + 0.25*np.clip(mx.predict(Xv),1e-5,1-1e-5) + 0.20*np.clip(me.predict(Xv),1e-5,1-1e-5)
    p1b += (0.30*np.clip(mc.predict(Xte_1b),1e-5,1-1e-5) + 0.25*np.clip(ml.predict(Xte_1b),1e-5,1-1e-5) + 0.25*np.clip(mx.predict(Xte_1b),1e-5,1-1e-5) + 0.20*np.clip(me.predict(Xte_1b),1e-5,1-1e-5)) / N_FOLDS

    # Block 2 Distilled 2D Surface (X10, X11)
    X2t, y2t, X2v, y2v = Xtr_2.iloc[ti], y_soft_b2[ti], Xtr_2.iloc[vi], y_soft_b2[vi]
    mc2 = CatBoostRegressor(loss_function="RMSE", iterations=550, learning_rate=0.04, depth=4, l2_leaf_reg=8.0, random_seed=SEED+fold, allow_writing_files=False, verbose=0)
    mc2.fit(X2t, y2t, eval_set=(X2v, y2v), early_stopping_rounds=40, verbose=False)
    ml2 = lgb.LGBMRegressor(objective="xentropy", n_estimators=500, learning_rate=0.03, num_leaves=15, subsample=0.8, min_child_samples=60, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml2.fit(X2t, y2t, eval_set=[(X2v, y2v)], callbacks=[lgb.early_stopping(35, verbose=False)])
    o2_gbdt[vi] = 0.5 * (np.clip(mc2.predict(X2v), 1e-5, 1-1e-5) + np.clip(ml2.predict(X2v), 1e-5, 1-1e-5))
    p2_gbdt += 0.5 * (np.clip(mc2.predict(Xte_2), 1e-5, 1-1e-5) + np.clip(ml2.predict(Xte_2), 1e-5, 1-1e-5)) / N_FOLDS

    # Block 2 Pure 2D Penalized B-Spline Logistic (Ultra-Smooth!)
    sp2 = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    Z2t = sp2.fit_transform(X2t[["sqrt_x10", "sqrt_x11"]].values)
    Z2v = sp2.transform(X2v[["sqrt_x10", "sqrt_x11"]].values)
    Z2e = sp2.transform(Xte_2[["sqrt_x10", "sqrt_x11"]].values)
    # Add pairwise spline interaction
    Z2t_f = np.hstack([Z2t, (X2t["sqrt_x10"]*X2t["sqrt_x11"]).values[:,None]])
    Z2v_f = np.hstack([Z2v, (X2v["sqrt_x10"]*X2v["sqrt_x11"]).values[:,None]])
    Z2e_f = np.hstack([Z2e, (Xte_2["sqrt_x10"]*Xte_2["sqrt_x11"]).values[:,None]])
    sc2 = StandardScaler()
    Z2t_f = sc2.fit_transform(Z2t_f); Z2v_f = sc2.transform(Z2v_f); Z2e_f = sc2.transform(Z2e_f)
    lr2 = LogisticRegression(C=0.5, max_iter=300)
    lr2.fit(Z2t_f, y_tr[ti])
    o2_spl[vi] = lr2.predict_proba(Z2v_f)[:, 1]; p2_spl += lr2.predict_proba(Z2e_f)[:, 1] / N_FOLDS

o1b_cal, p1b_cal = calibrate_oof_test(o1b, p1b, y_tr)
o2g_cal, p2g_cal = calibrate_oof_test(o2_gbdt, p2_gbdt, y_tr)
o2s_cal, p2s_cal = calibrate_oof_test(o2_spl, p2_spl, y_tr)

print(f"  B1B_Core_Distill Cal | AUC={roc_auc_score(y_tr, o1b_cal):.5f} | Brier={brier_score_loss(y_tr, o1b_cal):.5f}")
print(f"  B2_GBDT_Distill  Cal | AUC={roc_auc_score(y_tr, o2g_cal):.5f} | Brier={brier_score_loss(y_tr, o2g_cal):.5f}")
print(f"  B2_2D_Spline     Cal | AUC={roc_auc_score(y_tr, o2s_cal):.5f} | Brier={brier_score_loss(y_tr, o2s_cal):.5f}")

oof_df["b1b_cal_distill"] = o1b_cal.astype(np.float32); tst_df["b1b_cal_distill"] = p1b_cal.astype(np.float32)
oof_df["b2_cal_distill"]  = o2g_cal.astype(np.float32); tst_df["b2_cal_distill"]  = p2g_cal.astype(np.float32)
oof_df["b2_cal_spline"]   = o2s_cal.astype(np.float32); tst_df["b2_cal_spline"]   = p2s_cal.astype(np.float32)

# Save calibrated Median-of-Means (trimmed mean dropping min & max across 8 B1A families!)
cal_o_mat = np.column_stack([logit(oof_df[f"b1a_cal_{k}"].values) for k in fams])
cal_t_mat = np.column_stack([logit(tst_df[f"b1a_cal_{k}"].values) for k in fams])
# Trimmed mean (drop 1 highest & 1 lowest family per row -> Sub-Gaussian MoM!)
o_mom = np.mean(np.sort(cal_o_mat, axis=1)[:, 1:-1], axis=1)
t_mom = np.mean(np.sort(cal_t_mat, axis=1)[:, 1:-1], axis=1)
oof_df["b1a_cal_mom_prob"] = sigmoid(o_mom).astype(np.float32)
tst_df["b1a_cal_mom_prob"] = sigmoid(t_mom).astype(np.float32)
# Also save borderline disagreement SD across the 8 families!
oof_df["b1a_fam_sd"] = np.std(cal_o_mat, axis=1).astype(np.float32)
tst_df["b1a_fam_sd"] = np.std(cal_t_mat, axis=1).astype(np.float32)

print(f"\n>>> [FINAL GEN-2 B1A CAL-MoM] OOF AUC = {roc_auc_score(y_tr, oof_df['b1a_cal_mom_prob']):.5f} | Brier = {brier_score_loss(y_tr, oof_df['b1a_cal_mom_prob']):.5f} | LogLoss = {log_loss(y_tr, oof_df['b1a_cal_mom_prob']):.5f}")
oof_df.to_parquet("/kaggle/working/exp029_oof_probs.parquet", index=False)
tst_df.to_parquet("/kaggle/working/exp029_test_probs.parquet", index=False)
print(f"[DONE] Saved exp029_oof_probs.parquet {oof_df.shape} & exp029_test_probs.parquet {tst_df.shape} in {time.time()-T0:.1f}s")
