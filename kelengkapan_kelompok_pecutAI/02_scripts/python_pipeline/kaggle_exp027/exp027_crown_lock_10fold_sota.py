#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_027 (PRD v11.0 Stage 1, Kaggle Cloud Non-Sub, 0 Quota):
#           10-Fold 7-Family SOTA Block-Decoupled Architecture
#   - BLOCK 1A: X1..X9 ONLY + Inverted-U & Hurdle FE (CB6, CB8, LGB31, LGB63,
#               XGB6, XGB8, ExtraTrees, RandomForest, RankGauss-MLP)
#   - BLOCK 1B: Core X5,X7,X8,X9 ONLY + Inverted-U FE (CB, LGB, XGB, ET)
#   - BLOCK 2 : X10,X11 ONLY 2D Smooth Surface (CB, LGB, XGB, ET — zero clip!)
# ==============================================================================
import glob
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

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
print(f"[DATA] Train={tr.shape} (pos={y_tr.mean():.4f}), Test={te.shape}")

def fe_block1a(df_in):
    c9 = [f"X{i}" for i in range(1, 10)]
    d = df_in[c9].copy()
    # Boundary spikes
    d["is_x8_zero"] = (d["X8"] <= 0).astype(np.float32)
    d["is_x9_zero"] = (d["X9"] <= 0).astype(np.float32)
    d["is_x5_one"]  = (d["X5"] >= 0.9999).astype(np.float32)
    d["is_x7_one"]  = (d["X7"] >= 0.9999).astype(np.float32)
    d["is_x4_zero"] = (d["X4"] <= 0).astype(np.float32)
    d["is_x1_zero"] = (d["X1"] <= 0).astype(np.float32)
    d["is_x6_zero"] = (d["X6"] <= 0).astype(np.float32)
    # Inverted-U continuous-without-spike features (discovered in EXP_026B!)
    d["x5_clean"]     = d["X5"] * (1.0 - d["is_x5_one"])
    d["x7_clean"]     = d["X7"] * (1.0 - d["is_x7_one"])
    d["log_1m_x5"]    = np.log1p(np.clip(1.0 - d["X5"], 0, None))
    d["log_1m_x7"]    = np.log1p(np.clip(1.0 - d["X7"], 0, None))
    d["x5_dist85_sq"] = (d["X5"] - 0.85) ** 2
    d["x7_dist85_sq"] = (d["X7"] - 0.85) ** 2
    # Domain ratios & products (100% X1..X9 In-Dist!)
    d["x8_per_x9"]  = d["X8"] / (d["X9"] + 1.0)
    d["x2_per_x1"]  = d["X2"] / (d["X1"] + 1.0)
    d["x2_per_x3"]  = d["X2"] / (d["X3"] + 1.0)
    d["x6_per_x2"]  = d["X6"] / (d["X2"] + 1.0)
    d["x6_per_x9"]  = d["X6"] / (d["X9"] + 1.0)
    d["x9_per_x2"]  = d["X9"] / (d["X2"] + 1.0)
    d["x3_per_x1"]  = d["X3"] / (d["X1"] + 1.0)
    d["x4_x5"]      = d["X4"] * d["X5"]
    d["x5_x7"]      = d["X5"] * d["X7"]
    d["x4_x7"]      = d["X4"] * d["X7"]
    for c in ("X1", "X2", "X3", "X6", "X8", "X9"):
        d[f"sqrt_{c}"] = np.sqrt(np.clip(d[c], 0, None))
    return d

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

Xtr_1a, Xte_1a = fe_block1a(tr), fe_block1a(te)
Xtr_1b, Xte_1b = fe_block1b(tr), fe_block1b(te)
Xtr_2,  Xte_2  = fe_block2(tr),  fe_block2(te)

N_FOLDS = 10
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_df = pd.DataFrame({"ID": tr["ID"].astype(np.int32).values, "Y": y_tr.astype(np.int32)})
tst_df = pd.DataFrame({"ID": te["ID"].astype(np.int32).values})

# ==============================================================================
# BLOCK 1A: 10-Fold 7-Family SOTA on X1..X9 ONLY
# ==============================================================================
print(f"\n[BLOCK 1A] 10-Fold 7-Family SOTA on X1..X9 ONLY (shape={Xtr_1a.shape})")
fams = ("cb6", "cb8", "lgb31", "lgb63", "xgb6", "xgb8", "et", "rf", "mlp")
o1a = {k: np.zeros(len(tr)) for k in fams}
p1a = {k: np.zeros(len(te)) for k in fams}

for fold, (ti, vi) in enumerate(skf.split(Xtr_1a, y_tr)):
    Xt, yt, Xv, yv = Xtr_1a.iloc[ti], y_tr[ti], Xtr_1a.iloc[vi], y_tr[vi]

    m = CatBoostClassifier(iterations=850, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    m.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=50, verbose=False)
    o1a["cb6"][vi] = m.predict_proba(Xv)[:, 1]; p1a["cb6"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = CatBoostClassifier(iterations=700, learning_rate=0.035, depth=8, l2_leaf_reg=8.0, eval_metric="AUC", random_seed=SEED+100+fold, verbose=0)
    m.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=50, verbose=False)
    o1a["cb8"][vi] = m.predict_proba(Xv)[:, 1]; p1a["cb8"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.75, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(45, verbose=False)])
    o1a["lgb31"][vi] = m.predict_proba(Xv)[:, 1]; p1a["lgb31"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.025, num_leaves=63, subsample=0.8, colsample_bytree=0.70, min_child_samples=60, reg_lambda=5.0, random_state=SEED+200+fold, n_jobs=-1, verbose=-1)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(45, verbose=False)])
    o1a["lgb63"][vi] = m.predict_proba(Xv)[:, 1]; p1a["lgb63"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = xgb.XGBClassifier(n_estimators=700, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.75, min_child_weight=20, eval_metric="auc", early_stopping_rounds=45, random_state=SEED+fold, n_jobs=-1)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    o1a["xgb6"][vi] = m.predict_proba(Xv)[:, 1]; p1a["xgb6"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = xgb.XGBClassifier(n_estimators=650, learning_rate=0.025, max_depth=8, subsample=0.8, colsample_bytree=0.70, min_child_weight=35, reg_lambda=5.0, eval_metric="auc", early_stopping_rounds=45, random_state=SEED+300+fold, n_jobs=-1)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    o1a["xgb8"][vi] = m.predict_proba(Xv)[:, 1]; p1a["xgb8"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = ExtraTreesClassifier(n_estimators=220, max_depth=18, min_samples_leaf=8, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    m.fit(Xt, yt)
    o1a["et"][vi] = m.predict_proba(Xv)[:, 1]; p1a["et"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    m = RandomForestClassifier(n_estimators=220, max_depth=16, min_samples_leaf=10, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    m.fit(Xt, yt)
    o1a["rf"][vi] = m.predict_proba(Xv)[:, 1]; p1a["rf"] += m.predict_proba(Xte_1a)[:, 1] / N_FOLDS

    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED+fold)
    Xt_q = qt.fit_transform(Xt); Xv_q = qt.transform(Xv); Xte_q = qt.transform(Xte_1a)
    m = MLPClassifier(hidden_layer_sizes=(96, 48), alpha=1e-2, batch_size=256, max_iter=35, early_stopping=True, n_iter_no_change=5, random_state=SEED+fold)
    m.fit(Xt_q, yt)
    o1a["mlp"][vi] = m.predict_proba(Xv_q)[:, 1]; p1a["mlp"] += m.predict_proba(Xte_q)[:, 1] / N_FOLDS

w1a = {"cb6": 0.16, "cb8": 0.14, "lgb31": 0.13, "lgb63": 0.11, "xgb6": 0.12, "xgb8": 0.10, "et": 0.10, "rf": 0.08, "mlp": 0.06}
o1a_ens = np.zeros(len(tr)); p1a_ens = np.zeros(len(te))
for k in fams:
    print(f"  B1A_{k:<5s} OOF AUC = {roc_auc_score(y_tr, o1a[k]):.5f}")
    oof_df[f"b1a_{k}"] = o1a[k].astype(np.float32); tst_df[f"b1a_{k}"] = p1a[k].astype(np.float32)
    o1a_ens += w1a[k] * o1a[k]; p1a_ens += w1a[k] * p1a[k]
oof_df["b1a_sota_ens"] = o1a_ens.astype(np.float32); tst_df["b1a_sota_ens"] = p1a_ens.astype(np.float32)
print(f"  >>> B1A_SOTA_ENS (10-Fold 7-Fam) OOF AUC = {roc_auc_score(y_tr, o1a_ens):.5f} ({time.time()-T0:.1f}s)")

# ==============================================================================
# BLOCK 1B: 10-Fold Core SOTA (X5, X7, X8, X9 ONLY + Inverted-U FE)
# ==============================================================================
print(f"\n[BLOCK 1B] 10-Fold Core SOTA (X5,X7,X8,X9 ONLY, shape={Xtr_1b.shape})")
o1b, p1b = np.zeros(len(tr)), np.zeros(len(te))
for fold, (ti, vi) in enumerate(skf.split(Xtr_1b, y_tr)):
    Xt, yt, Xv, yv = Xtr_1b.iloc[ti], y_tr[ti], Xtr_1b.iloc[vi], y_tr[vi]
    mc = CatBoostClassifier(iterations=750, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=50, verbose=False)
    ml = lgb.LGBMClassifier(n_estimators=650, learning_rate=0.03, num_leaves=31, subsample=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(45, verbose=False)])
    mx = xgb.XGBClassifier(n_estimators=650, learning_rate=0.03, max_depth=6, subsample=0.8, min_child_weight=20, eval_metric="auc", early_stopping_rounds=45, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    me = ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=10, random_state=SEED+fold, n_jobs=-1)
    me.fit(Xt, yt)
    o1b[vi] = 0.30*mc.predict_proba(Xv)[:,1] + 0.25*ml.predict_proba(Xv)[:,1] + 0.25*mx.predict_proba(Xv)[:,1] + 0.20*me.predict_proba(Xv)[:,1]
    p1b += (0.30*mc.predict_proba(Xte_1b)[:,1] + 0.25*ml.predict_proba(Xte_1b)[:,1] + 0.25*mx.predict_proba(Xte_1b)[:,1] + 0.20*me.predict_proba(Xte_1b)[:,1]) / N_FOLDS
oof_df["b1b_core_sota"] = o1b.astype(np.float32); tst_df["b1b_core_sota"] = p1b.astype(np.float32)
print(f"  >>> B1B_CORE_SOTA OOF AUC = {roc_auc_score(y_tr, o1b):.5f} ({time.time()-T0:.1f}s)")

# ==============================================================================
# BLOCK 2: 10-Fold 2D Smooth Non-Linear Surface (X10, X11 ONLY)
# ==============================================================================
print(f"\n[BLOCK 2] 10-Fold 2D Smooth Surface (X10,X11 ONLY, shape={Xtr_2.shape})")
o2, p2 = np.zeros(len(tr)), np.zeros(len(te))
for fold, (ti, vi) in enumerate(skf.split(Xtr_2, y_tr)):
    Xt, yt, Xv, yv = Xtr_2.iloc[ti], y_tr[ti], Xtr_2.iloc[vi], y_tr[vi]
    mc = CatBoostClassifier(iterations=600, learning_rate=0.04, depth=4, l2_leaf_reg=8.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=45, verbose=False)
    ml = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, subsample=0.8, min_child_samples=60, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    mx = xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, min_child_weight=35, eval_metric="auc", early_stopping_rounds=40, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    me = ExtraTreesClassifier(n_estimators=180, max_depth=10, min_samples_leaf=25, random_state=SEED+fold, n_jobs=-1)
    me.fit(Xt, yt)
    o2[vi] = 0.30*mc.predict_proba(Xv)[:,1] + 0.25*ml.predict_proba(Xv)[:,1] + 0.25*mx.predict_proba(Xv)[:,1] + 0.20*me.predict_proba(Xv)[:,1]
    p2 += (0.30*mc.predict_proba(Xte_2)[:,1] + 0.25*ml.predict_proba(Xte_2)[:,1] + 0.25*mx.predict_proba(Xte_2)[:,1] + 0.20*me.predict_proba(Xte_2)[:,1]) / N_FOLDS
oof_df["b2_x1011_sota"] = o2.astype(np.float32); tst_df["b2_x1011_sota"] = p2.astype(np.float32)
print(f"  >>> B2_X1011_SOTA OOF AUC = {roc_auc_score(y_tr, o2):.5f} ({time.time()-T0:.1f}s)")

oof_df.to_parquet("/kaggle/working/exp027_oof_probs.parquet", index=False)
tst_df.to_parquet("/kaggle/working/exp027_test_probs.parquet", index=False)
print(f"\n[DONE] Saved exp027_oof_probs.parquet {oof_df.shape} & exp027_test_probs.parquet {tst_df.shape} in {time.time()-T0:.1f}s")
