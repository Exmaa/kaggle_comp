#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_026 (PRD v10.0 Stage 1, Kaggle Cloud Non-Sub, 0 Quota):
#           Block-Decoupled 100% In-Distribution 45,000-Row Non-Linear Ensemble
#   - BLOCK 1A: X1..X9 ONLY + Boundary Spikes & Ratios (5-Fam: CB+LGB+XGB+RF+ET)
#   - BLOCK 1B: Core X5,X7,X8,X9 ONLY + Spikes & Ratios (CB+LGB+XGB)
#   - BLOCK 2A: X10,X11 ONLY 2D Non-Linear Curve (CB+LGB+XGB)
#   - BLOCK 2B: X10,X11 ONLY Strictly Monotonic (-1,-1) 2D Curve (LGB+XGB)
#   Saves BOTH OOF (45k) & Test (5k) probabilities for exact Score PSI & KS audit!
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
    d["is_x8_zero"] = (d["X8"] <= 0).astype(np.float32)
    d["is_x9_zero"] = (d["X9"] <= 0).astype(np.float32)
    d["is_x5_one"]  = (d["X5"] >= 0.9999).astype(np.float32)
    d["is_x7_one"]  = (d["X7"] >= 0.9999).astype(np.float32)
    d["is_x4_zero"] = (d["X4"] <= 0).astype(np.float32)
    d["x8_per_x9"]  = d["X8"] / (d["X9"] + 1.0)
    d["x2_per_x1"]  = d["X2"] / (d["X1"] + 1.0)
    d["x6_per_x9"]  = d["X6"] / (d["X9"] + 1.0)
    d["x3_per_x1"]  = d["X3"] / (d["X1"] + 1.0)
    d["x5_times_x7"] = d["X5"] * d["X7"]
    d["sqrt_x8"]    = np.sqrt(np.clip(d["X8"], 0, None))
    d["sqrt_x9"]    = np.sqrt(np.clip(d["X9"], 0, None))
    return d

def fe_block1b(df_in):
    d = df_in[["X5", "X7", "X8", "X9"]].copy()
    d["is_x8_zero"] = (d["X8"] <= 0).astype(np.float32)
    d["is_x9_zero"] = (d["X9"] <= 0).astype(np.float32)
    d["is_x5_one"]  = (d["X5"] >= 0.9999).astype(np.float32)
    d["is_x7_one"]  = (d["X7"] >= 0.9999).astype(np.float32)
    d["x8_per_x9"]  = d["X8"] / (d["X9"] + 1.0)
    d["x5_times_x7"] = d["X5"] * d["X7"]
    return d

def fe_block2(df_in):
    d = df_in[["X10", "X11"]].copy()
    d["sqrt_x10"]    = np.sqrt(np.clip(d["X10"], 0, None))
    d["sqrt_x11"]    = np.sqrt(np.clip(d["X11"], 0, None))
    d["x10_per_x11"] = d["X10"] / (d["X11"] + 1.0)
    d["x10_times_x11"] = d["X10"] * d["X11"]
    return d

Xtr_1a, Xte_1a = fe_block1a(tr), fe_block1a(te)
Xtr_1b, Xte_1b = fe_block1b(tr), fe_block1b(te)
Xtr_2a, Xte_2a = fe_block2(tr),  fe_block2(te)
Xtr_2b, Xte_2b = tr[["X10", "X11"]].copy(), te[["X10", "X11"]].copy()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_df = pd.DataFrame({"ID": tr["ID"].astype(np.int32).values, "Y": y_tr.astype(np.int32)})
tst_df = pd.DataFrame({"ID": te["ID"].astype(np.int32).values})

# --- BLOCK 1A: X1..X9 ONLY (5-Family Non-Linear) ---
print("\n[BLOCK 1A] 45k Non-Linear 5-Family on X1..X9 ONLY (100% In-Dist)")
o1a = {k: np.zeros(len(tr)) for k in ("lgb", "xgb", "cb", "rf", "et")}
p1a = {k: np.zeros(len(te)) for k in ("lgb", "xgb", "cb", "rf", "et")}
for fold, (ti, vi) in enumerate(skf.split(Xtr_1a, y_tr)):
    Xt, yt, Xv, yv = Xtr_1a.iloc[ti], y_tr[ti], Xtr_1a.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    o1a["lgb"][vi] = ml.predict_proba(Xv)[:, 1]; p1a["lgb"] += ml.predict_proba(Xte_1a)[:, 1] / 5.0

    mx = xgb.XGBClassifier(n_estimators=700, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, eval_metric="auc", early_stopping_rounds=50, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    o1a["xgb"][vi] = mx.predict_proba(Xv)[:, 1]; p1a["xgb"] += mx.predict_proba(Xte_1a)[:, 1] / 5.0

    mc = CatBoostClassifier(iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=60, verbose=False)
    o1a["cb"][vi] = mc.predict_proba(Xv)[:, 1]; p1a["cb"] += mc.predict_proba(Xte_1a)[:, 1] / 5.0

    mr = RandomForestClassifier(n_estimators=250, max_depth=14, min_samples_leaf=15, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    mr.fit(Xt, yt)
    o1a["rf"][vi] = mr.predict_proba(Xv)[:, 1]; p1a["rf"] += mr.predict_proba(Xte_1a)[:, 1] / 5.0

    me = ExtraTreesClassifier(n_estimators=250, max_depth=16, min_samples_leaf=10, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    me.fit(Xt, yt)
    o1a["et"][vi] = me.predict_proba(Xv)[:, 1]; p1a["et"] += me.predict_proba(Xte_1a)[:, 1] / 5.0

for k in o1a:
    print(f"  B1A_{k:<3s} OOF AUC = {roc_auc_score(y_tr, o1a[k]):.5f}")
    oof_df[f"b1a_{k}"] = o1a[k].astype(np.float32); tst_df[f"b1a_{k}"] = p1a[k].astype(np.float32)
oof_df["b1a_ens"] = (0.25*o1a["cb"] + 0.25*o1a["lgb"] + 0.25*o1a["xgb"] + 0.15*o1a["rf"] + 0.10*o1a["et"]).astype(np.float32)
tst_df["b1a_ens"] = (0.25*p1a["cb"] + 0.25*p1a["lgb"] + 0.25*p1a["xgb"] + 0.15*p1a["rf"] + 0.10*p1a["et"]).astype(np.float32)
print(f"  >>> B1A_ENS OOF AUC = {roc_auc_score(y_tr, oof_df['b1a_ens']):.5f}")

# --- BLOCK 1B: Core X5, X7, X8, X9 ONLY ---
print("\n[BLOCK 1B] 45k Non-Linear Core (X5,X7,X8,X9 ONLY)")
o1b, p1b = np.zeros(len(tr)), np.zeros(len(te))
for fold, (ti, vi) in enumerate(skf.split(Xtr_1b, y_tr)):
    Xt, yt, Xv, yv = Xtr_1b.iloc[ti], y_tr[ti], Xtr_1b.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    mx = xgb.XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8, min_child_weight=20, eval_metric="auc", early_stopping_rounds=50, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    mc = CatBoostClassifier(iterations=800, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=60, verbose=False)
    o1b[vi] = (ml.predict_proba(Xv)[:, 1] + mx.predict_proba(Xv)[:, 1] + mc.predict_proba(Xv)[:, 1]) / 3.0
    p1b += (ml.predict_proba(Xte_1b)[:, 1] + mx.predict_proba(Xte_1b)[:, 1] + mc.predict_proba(Xte_1b)[:, 1]) / 15.0
print(f"  >>> B1B_CORE4 OOF AUC = {roc_auc_score(y_tr, o1b):.5f}")
oof_df["b1b_core_ens"] = o1b.astype(np.float32); tst_df["b1b_core_ens"] = p1b.astype(np.float32)

# --- BLOCK 2A: X10, X11 ONLY (Unconstrained 2D Non-Linear) ---
print("\n[BLOCK 2A] 45k 2D Non-Linear on X10, X11 ONLY")
o2a, p2a = np.zeros(len(tr)), np.zeros(len(te))
for fold, (ti, vi) in enumerate(skf.split(Xtr_2a, y_tr)):
    Xt, yt, Xv, yv = Xtr_2a.iloc[ti], y_tr[ti], Xtr_2a.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, subsample=0.8, min_child_samples=60, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    mc = CatBoostClassifier(iterations=600, learning_rate=0.04, depth=4, l2_leaf_reg=8.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=50, verbose=False)
    o2a[vi] = 0.5 * (ml.predict_proba(Xv)[:, 1] + mc.predict_proba(Xv)[:, 1])
    p2a += 0.5 * (ml.predict_proba(Xte_2a)[:, 1] + mc.predict_proba(Xte_2a)[:, 1]) / 5.0
print(f"  >>> B2A_X1011 OOF AUC = {roc_auc_score(y_tr, o2a):.5f}")
oof_df["b2a_x1011_ens"] = o2a.astype(np.float32); tst_df["b2a_x1011_ens"] = p2a.astype(np.float32)

# --- BLOCK 2B: X10, X11 ONLY Strictly Monotonic (-1, -1) ---
print("\n[BLOCK 2B] 45k Strictly Monotonic (-1,-1) 2D Curve on X10, X11 ONLY")
o2b, p2b = np.zeros(len(tr)), np.zeros(len(te))
for fold, (ti, vi) in enumerate(skf.split(Xtr_2b, y_tr)):
    Xt, yt, Xv, yv = Xtr_2b.iloc[ti], y_tr[ti], Xtr_2b.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, monotone_constraints=[-1, -1], subsample=0.8, min_child_samples=60, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    mx = xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=4, monotone_constraints=(-1, -1), subsample=0.8, min_child_weight=30, eval_metric="auc", early_stopping_rounds=40, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    o2b[vi] = 0.5 * (ml.predict_proba(Xv)[:, 1] + mx.predict_proba(Xv)[:, 1])
    p2b += 0.5 * (ml.predict_proba(Xte_2b)[:, 1] + mx.predict_proba(Xte_2b)[:, 1]) / 5.0
print(f"  >>> B2B_X1011_MONO OOF AUC = {roc_auc_score(y_tr, o2b):.5f}")
oof_df["b2b_x1011_mono"] = o2b.astype(np.float32); tst_df["b2b_x1011_mono"] = p2b.astype(np.float32)

oof_df.to_parquet("/kaggle/working/exp026_oof_probs.parquet", index=False)
tst_df.to_parquet("/kaggle/working/exp026_test_probs.parquet", index=False)
print(f"\n[DONE] Saved exp026_oof_probs.parquet {oof_df.shape} & exp026_test_probs.parquet {tst_df.shape} in {time.time()-T0:.1f}s")
