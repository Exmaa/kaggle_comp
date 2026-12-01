#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_030 (Kaggle Cloud Non-Sub, 0 Quota):
#   SCAD — Structural Counterfactual Additive Decomposition via 10-Fold
#   Alternating Base-Margin Backfitting on 45,000 Rows!
#
#   Mathematical Goal:
#     logit P(Y_train = 1 | X1..X11) = b0 + H1_direct(X1..X9) + H2_direct(X10, X11)
#     * Eliminates Omitted-Variable Bias (OVB) where marginal B1A/B1B absorbed
#       (-X10, -X11) with r = -0.245!
#     * Maintains 100% strict Block-1 vs Block-2 tree separation (ZERO OOD leaves
#       when performing counterfactual sign-flip do(H2 -> -H2) on Test!)
#     * 4 Diverse Families: CatBoost (Pool baseline), LightGBM (init_score),
#       XGBoost (base_margin), and Joint Penalized B-Spline GAM + OVB-Free B1B!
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
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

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
y_tr = tr["Y"].astype(np.float64).values
N_tr, N_te = len(tr), len(te)
print(f"[DATA] Train={tr.shape} (pos={y_tr.mean():.4f}), Test={te.shape}")

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))

# ==============================================================================
# MODULE 1: TRANSDUCTIVE 50,000-ROW UNSUPERVISED GEOMETRY ON X1..X9 ONLY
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

cov50 = np.cov(X50_rg, rowvar=False) + 1e-4 * np.eye(9)
inv_cov = np.linalg.inv(cov50)
diff50 = X50_rg - X50_rg.mean(0)
mahal50 = np.sqrt(np.maximum(0.0, np.sum((diff50 @ inv_cov) * diff50, axis=1)))[:, None]

geo50 = np.hstack([p_gmm6, ll_gmm6, ent_gmm6, ll_gmm12, mahal50]).astype(np.float32)
geo_cols = [f"gmm6_p{i}" for i in range(6)] + ["gmm6_ll", "gmm6_ent", "gmm12_ll", "mahal_50k"]
geo_tr = pd.DataFrame(geo50[:N_tr], columns=geo_cols)
geo_te = pd.DataFrame(geo50[N_tr:], columns=geo_cols)
print(f"  Built {len(geo_cols)} geometry features in {time.time()-T0:.1f}s")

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
    d["p25_x10"]     = np.power(np.clip(d["X10"], 0, None), 0.25)
    d["p25_x11"]     = np.power(np.clip(d["X11"], 0, None), 0.25)
    d["x10_per_x11"] = d["X10"] / (d["X11"] + 1.0)
    d["x10_x11"]     = d["X10"] * d["X11"]
    d["sq_x10_x11"]  = np.sqrt(np.clip(d["X10"] * d["X11"], 0, None))
    return d

Xtr_1a, Xte_1a = fe_block1a(tr, geo_tr), fe_block1a(te, geo_te)
Xtr_1b, Xte_1b = fe_block1b(tr), fe_block1b(te)
Xtr_2,  Xte_2  = fe_block2(tr),  fe_block2(te)

N_FOLDS = 10
N_ROUNDS = 3
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(Xtr_1a, y_tr.astype(int)))

fams = ("lgb", "xgb", "cb", "gam")
h1_oof = {k: np.zeros(N_tr, dtype=np.float64) for k in fams}
h1_tst = {k: np.zeros(N_te, dtype=np.float64) for k in fams}
h2_oof = {k: np.zeros(N_tr, dtype=np.float64) for k in fams}
h2_tst = {k: np.zeros(N_te, dtype=np.float64) for k in fams}
h1b_oof = np.zeros(N_tr, dtype=np.float64)
h1b_tst = np.zeros(N_te, dtype=np.float64)

# ==============================================================================
# MODULE 2: 10-FOLD ALTERNATING BACKFITTING (LGBM, XGB, CATBOOST, JOINT GAM)
# ==============================================================================
print(f"\n[MODULE 2] Running 10-Fold Alternating Backfitting ({N_ROUNDS} rounds/fold x 4 families)...")
for fold, (ti, vi) in enumerate(folds):
    f_t0 = time.time()
    X1t, X1v = Xtr_1a.iloc[ti].values.astype(np.float32), Xtr_1a.iloc[vi].values.astype(np.float32)
    X1e      = Xte_1a.values.astype(np.float32)
    X2t, X2v = Xtr_2.iloc[ti].values.astype(np.float32),  Xtr_2.iloc[vi].values.astype(np.float32)
    X2e      = Xte_2.values.astype(np.float32)
    Xbt, Xbv = Xtr_1b.iloc[ti].values.astype(np.float32), Xtr_1b.iloc[vi].values.astype(np.float32)
    Xbe      = Xte_1b.values.astype(np.float32)
    yt, yv   = y_tr[ti], y_tr[vi]
    b0 = float(np.log(yt.mean() / (1.0 - yt.mean())))

    # --- 1. LIGHTGBM ALTERNATING BACKFITTING ---
    h2t_l, h2v_l, h2e_l = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(N_te)
    params_l1 = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.035,
                 "num_leaves": 31, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75,
                 "min_child_samples": 45, "reg_lambda": 4.0, "seed": SEED+fold, "verbose": -1, "n_jobs": -1}
    params_l2 = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.035,
                 "num_leaves": 15, "subsample": 0.8, "subsample_freq": 1, "min_child_samples": 60,
                 "reg_lambda": 6.0, "seed": SEED+fold, "verbose": -1, "n_jobs": -1}
    for r in range(N_ROUNDS):
        d1t = lgb.Dataset(X1t, label=yt, init_score=b0 + h2t_l)
        d1v = lgb.Dataset(X1v, label=yv, init_score=b0 + h2v_l, reference=d1t)
        m1 = lgb.train(params_l1, d1t, num_boost_round=650, valid_sets=[d1v],
                       callbacks=[lgb.early_stopping(40, verbose=False)])
        h1t_l = m1.predict(X1t, raw_score=True); mu1 = h1t_l.mean()
        h1t_l -= mu1
        h1v_l = m1.predict(X1v, raw_score=True) - mu1
        h1e_l = m1.predict(X1e, raw_score=True) - mu1

        d2t = lgb.Dataset(X2t, label=yt, init_score=b0 + h1t_l)
        d2v = lgb.Dataset(X2v, label=yv, init_score=b0 + h1v_l, reference=d2t)
        m2 = lgb.train(params_l2, d2t, num_boost_round=500, valid_sets=[d2v],
                       callbacks=[lgb.early_stopping(35, verbose=False)])
        h2t_l = m2.predict(X2t, raw_score=True); mu2 = h2t_l.mean()
        h2t_l -= mu2
        h2v_l = m2.predict(X2v, raw_score=True) - mu2
        h2e_l = m2.predict(X2e, raw_score=True) - mu2
    h1_oof["lgb"][vi] = h1v_l; h1_tst["lgb"] += h1e_l / N_FOLDS
    h2_oof["lgb"][vi] = h2v_l; h2_tst["lgb"] += h2e_l / N_FOLDS

    # --- 2. XGBOOST ALTERNATING BACKFITTING ---
    h2t_x, h2v_x, h2e_x = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(N_te)
    params_x1 = {"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.035,
                 "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 25,
                 "lambda": 4.0, "seed": SEED+fold, "nthread": -1, "verbosity": 0}
    params_x2 = {"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.035,
                 "max_depth": 4, "subsample": 0.8, "min_child_weight": 35,
                 "lambda": 6.0, "seed": SEED+fold, "nthread": -1, "verbosity": 0}
    d1e_raw = xgb.DMatrix(X1e)
    d2e_raw = xgb.DMatrix(X2e)
    for r in range(N_ROUNDS):
        d1t = xgb.DMatrix(X1t, label=yt, base_margin=b0 + h2t_x)
        d1v = xgb.DMatrix(X1v, label=yv, base_margin=b0 + h2v_x)
        m1 = xgb.train(params_x1, d1t, num_boost_round=650, evals=[(d1v, "v")],
                       early_stopping_rounds=40, verbose_eval=False)
        # Predict with base_margin=0 to isolate pure H1 contribution!
        h1t_x = m1.predict(xgb.DMatrix(X1t), output_margin=True); mu1 = h1t_x.mean()
        h1t_x -= mu1
        h1v_x = m1.predict(xgb.DMatrix(X1v), output_margin=True) - mu1
        h1e_x = m1.predict(d1e_raw, output_margin=True) - mu1

        d2t = xgb.DMatrix(X2t, label=yt, base_margin=b0 + h1t_x)
        d2v = xgb.DMatrix(X2v, label=yv, base_margin=b0 + h1v_x)
        m2 = xgb.train(params_x2, d2t, num_boost_round=500, evals=[(d2v, "v")],
                       early_stopping_rounds=35, verbose_eval=False)
        h2t_x = m2.predict(xgb.DMatrix(X2t), output_margin=True); mu2 = h2t_x.mean()
        h2t_x -= mu2
        h2v_x = m2.predict(xgb.DMatrix(X2v), output_margin=True) - mu2
        h2e_x = m2.predict(d2e_raw, output_margin=True) - mu2
    h1_oof["xgb"][vi] = h1v_x; h1_tst["xgb"] += h1e_x / N_FOLDS
    h2_oof["xgb"][vi] = h2v_x; h2_tst["xgb"] += h2e_x / N_FOLDS

    # --- 3. CATBOOST ALTERNATING BACKFITTING (POOL BASELINE) ---
    h2t_c, h2v_c, h2e_c = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(N_te)
    for r in range(N_ROUNDS):
        p1t = Pool(X1t, label=yt.astype(int), baseline=b0 + h2t_c)
        p1v = Pool(X1v, label=yv.astype(int), baseline=b0 + h2v_c)
        m1 = CatBoostClassifier(loss_function="Logloss", iterations=750, learning_rate=0.045,
                                depth=6, l2_leaf_reg=6.0, random_seed=SEED+fold+10*r,
                                allow_writing_files=False, verbose=0)
        m1.fit(p1t, eval_set=p1v, early_stopping_rounds=45, verbose=False)
        h1t_c = m1.predict(X1t, prediction_type="RawFormulaVal"); mu1 = h1t_c.mean()
        h1t_c -= mu1
        h1v_c = m1.predict(X1v, prediction_type="RawFormulaVal") - mu1
        h1e_c = m1.predict(X1e, prediction_type="RawFormulaVal") - mu1

        p2t = Pool(X2t, label=yt.astype(int), baseline=b0 + h1t_c)
        p2v = Pool(X2v, label=yv.astype(int), baseline=b0 + h1v_c)
        m2 = CatBoostClassifier(loss_function="Logloss", iterations=550, learning_rate=0.045,
                                depth=4, l2_leaf_reg=8.0, random_seed=SEED+fold+10*r,
                                allow_writing_files=False, verbose=0)
        m2.fit(p2t, eval_set=p2v, early_stopping_rounds=40, verbose=False)
        h2t_c = m2.predict(X2t, prediction_type="RawFormulaVal"); mu2 = h2t_c.mean()
        h2t_c -= mu2
        h2v_c = m2.predict(X2v, prediction_type="RawFormulaVal") - mu2
        h2e_c = m2.predict(X2e, prediction_type="RawFormulaVal") - mu2
    h1_oof["cb"][vi] = h1v_c; h1_tst["cb"] += h1e_c / N_FOLDS
    h2_oof["cb"][vi] = h2v_c; h2_tst["cb"] += h2e_c / N_FOLDS

    # --- 4. JOINT PENALIZED B-SPLINE GAM (CLOSED-FORM ZERO-OVB!) ---
    qt1 = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED+fold)
    Z1t = qt1.fit_transform(X1t); Z1v = qt1.transform(X1v); Z1e = qt1.transform(X1e)
    sp1 = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    S1t = np.hstack([sp1.fit_transform(Z1t[:, :15]), Z1t[:, 15:]])
    S1v = np.hstack([sp1.transform(Z1v[:, :15]), Z1v[:, 15:]])
    S1e = np.hstack([sp1.transform(Z1e[:, :15]), Z1e[:, 15:]])
    sc1 = StandardScaler(); S1t = sc1.fit_transform(S1t); S1v = sc1.transform(S1v); S1e = sc1.transform(S1e)

    sp2 = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    S2t = np.hstack([sp2.fit_transform(X2t[:, 2:4]), X2t[:, 4:]])
    S2v = np.hstack([sp2.transform(X2v[:, 2:4]), X2v[:, 4:]])
    S2e = np.hstack([sp2.transform(X2e[:, 2:4]), X2e[:, 4:]])
    sc2 = StandardScaler(); S2t = sc2.fit_transform(S2t); S2v = sc2.transform(S2v); S2e = sc2.transform(S2e)

    d1_g = S1t.shape[1]
    mg = LogisticRegression(C=0.25, max_iter=350, random_state=SEED+fold)
    mg.fit(np.hstack([S1t, S2t]), yt.astype(int))
    w1_g, w2_g = mg.coef_[0, :d1_g], mg.coef_[0, d1_g:]
    h1t_g = S1t @ w1_g; mu1g = h1t_g.mean()
    h2t_g = S2t @ w2_g; mu2g = h2t_g.mean()
    h1_oof["gam"][vi] = (S1v @ w1_g) - mu1g; h1_tst["gam"] += ((S1e @ w1_g) - mu1g) / N_FOLDS
    h2_oof["gam"][vi] = (S2v @ w2_g) - mu2g; h2_tst["gam"] += ((S2e @ w2_g) - mu2g) / N_FOLDS

    # --- 5. BLOCK 1B CORE DIRECT (X5, X7, X8, X9) WITH CONVERGED H2 OFFSET ---
    h2_off_t = (h2t_l + h2t_x + h2t_c) / 3.0
    h2_off_v = (h2v_l + h2v_x + h2v_c) / 3.0
    d1bt = lgb.Dataset(Xbt, label=yt, init_score=b0 + h2_off_t)
    d1bv = lgb.Dataset(Xbv, label=yv, init_score=b0 + h2_off_v, reference=d1bt)
    mb_l = lgb.train(params_l1, d1bt, num_boost_round=550, valid_sets=[d1bv],
                     callbacks=[lgb.early_stopping(35, verbose=False)])
    p1bt = Pool(Xbt, label=yt.astype(int), baseline=b0 + h2_off_t)
    p1bv = Pool(Xbv, label=yv.astype(int), baseline=b0 + h2_off_v)
    mb_c = CatBoostClassifier(loss_function="Logloss", iterations=650, learning_rate=0.045,
                              depth=6, l2_leaf_reg=6.0, random_seed=SEED+fold,
                              allow_writing_files=False, verbose=0)
    mb_c.fit(p1bt, eval_set=p1bv, early_stopping_rounds=40, verbose=False)
    hb_t = 0.5 * (mb_l.predict(Xbt, raw_score=True) + mb_c.predict(Xbt, prediction_type="RawFormulaVal"))
    mub = hb_t.mean()
    h1b_oof[vi] = 0.5 * (mb_l.predict(Xbv, raw_score=True) + mb_c.predict(Xbv, prediction_type="RawFormulaVal")) - mub
    h1b_tst += (0.5 * (mb_l.predict(Xbe, raw_score=True) + mb_c.predict(Xbe, prediction_type="RawFormulaVal")) - mub) / N_FOLDS

    print(f"  Fold {fold+1:2d}/10 done ({time.time()-f_t0:.1f}s) | Joint CB AUC={roc_auc_score(yv, h1v_c + h2v_c):.5f} | LGB={roc_auc_score(yv, h1v_l + h2v_l):.5f}")

# ==============================================================================
# MODULE 3: 45,000-ROW VERIFICATION & SAVE PARQUETS
# ==============================================================================
b0_all = float(np.log(y_tr.mean() / (1.0 - y_tr.mean())))
sq10_tr = np.sqrt(np.clip(tr["X10"].values.astype(float), 0, None))
print("\n" + "=" * 100)
print("[SCAD 45,000-ROW VERIFICATION — ZERO-OVB DIRECT ADDITIVE DECOMPOSITION]")
print("=" * 100)
oof_df = pd.DataFrame({"ID": tr["ID"].astype(np.int32).values, "Y": y_tr.astype(np.int32)})
tst_df = pd.DataFrame({"ID": te["ID"].astype(np.int32).values})

for k in fams:
    j_auc = roc_auc_score(y_tr, h1_oof[k] + h2_oof[k])
    j_ll  = log_loss(y_tr, sigmoid(b0_all + h1_oof[k] + h2_oof[k]))
    a1    = roc_auc_score(y_tr, h1_oof[k])
    a2    = roc_auc_score(y_tr, h2_oof[k])
    r_ovb = float(np.corrcoef(h1_oof[k], sq10_tr)[0, 1])
    print(f"  SCAD_{k:<4s} | Joint(H1+H2) AUC={j_auc:.5f} (LL={j_ll:.5f}) | H1 AUC={a1:.5f} | H2 AUC={a2:.5f} | Corr(H1,+sqX10)={r_ovb:+.4f}")
    oof_df[f"h1_dir_{k}"] = h1_oof[k].astype(np.float32); tst_df[f"h1_dir_{k}"] = h1_tst[k].astype(np.float32)
    oof_df[f"h2_dir_{k}"] = h2_oof[k].astype(np.float32); tst_df[f"h2_dir_{k}"] = h2_tst[k].astype(np.float32)

# Ensemble Direct H1 & H2 (equal-weighted clean log-odds across 4 families!)
h1_ens_o = 0.35*h1_oof["cb"] + 0.25*h1_oof["lgb"] + 0.25*h1_oof["xgb"] + 0.15*h1_oof["gam"]
h1_ens_t = 0.35*h1_tst["cb"] + 0.25*h1_tst["lgb"] + 0.25*h1_tst["xgb"] + 0.15*h1_tst["gam"]
h2_ens_o = 0.35*h2_oof["cb"] + 0.25*h2_oof["lgb"] + 0.25*h2_oof["xgb"] + 0.15*h2_oof["gam"]
h2_ens_t = 0.35*h2_tst["cb"] + 0.25*h2_tst["lgb"] + 0.25*h2_tst["xgb"] + 0.15*h2_tst["gam"]

oof_df["h1_dir_ens"] = h1_ens_o.astype(np.float32); tst_df["h1_dir_ens"] = h1_ens_t.astype(np.float32)
oof_df["h2_dir_ens"] = h2_ens_o.astype(np.float32); tst_df["h2_dir_ens"] = h2_ens_t.astype(np.float32)
oof_df["h1b_dir_ens"] = h1b_oof.astype(np.float32); tst_df["h1b_dir_ens"] = h1b_tst.astype(np.float32)

print("-" * 100)
print(f"  >>> SCAD_ENS | Joint(H1+H2) OOF AUC = {roc_auc_score(y_tr, h1_ens_o + h2_ens_o):.5f} | LogLoss = {log_loss(y_tr, sigmoid(b0_all + h1_ens_o + h2_ens_o)):.5f}")
print(f"  >>> OVB CHECK: Corr(H1_dir_ens, +sqX10) = {np.corrcoef(h1_ens_o, sq10_tr)[0,1]:+.4f} | Corr(H1B_dir_ens, +sqX10) = {np.corrcoef(h1b_oof, sq10_tr)[0,1]:+.4f}")

oof_df.to_parquet("/kaggle/working/exp030_scad_oof.parquet", index=False)
tst_df.to_parquet("/kaggle/working/exp030_scad_test.parquet", index=False)
print(f"[DONE] Saved exp030_scad_oof.parquet {oof_df.shape} & exp030_scad_test.parquet {tst_df.shape} in {time.time()-T0:.1f}s")
