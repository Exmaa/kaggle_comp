#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_025B (Kaggle Cloud Non-Sub, 0 Quota):
#           45,000-Row Non-Linear GBDT Ensemble (LightGBM + XGBoost + CatBoost
#           + RandomForest + ExtraTrees) with Quantile-Mirror X10/X11,
#           Monotonic Constraints, Core-6 Non-Linear, & Plan C Distillation!
# ==============================================================================
# Output: exp025b_test_probs.parquet (100% Parquet, ZERO CSV!)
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

# Locate competition files recursively across /kaggle/input
all_files = [f for f in glob.glob("/kaggle/input/**/*", recursive=True) if os.path.isfile(f)]
tr_files = [f for f in all_files if "train" in os.path.basename(f).lower() and (f.endswith(".csv") or f.endswith(".parquet"))]
te_files = [f for f in all_files if "test" in os.path.basename(f).lower() and (f.endswith(".csv") or f.endswith(".parquet"))]
print(f"[FILES] Found train={tr_files}, test={te_files}")
tr = pd.read_csv(tr_files[0]) if tr_files[0].endswith(".csv") else pd.read_parquet(tr_files[0])
te = pd.read_csv(te_files[0]) if te_files[0].endswith(".csv") else pd.read_parquet(te_files[0])

tr = tr.sort_values("ID").reset_index(drop=True)
te = te.sort_values("ID").reset_index(drop=True)
cols11 = [f"X{i}" for i in range(1, 12)]
core6  = ["X5", "X7", "X8", "X9", "X10", "X11"]
y_tr = tr["Y"].astype(int).values

print(f"[DATA] Train={tr.shape} (pos={y_tr.mean():.4f}), Test={te.shape}")

def quantile_mirror(arr_ref, arr_target):
    """Map each value in arr_target to F_ref^{-1}(1 - F_target(x)) preserving exact marginal distribution."""
    n = len(arr_target)
    ranks = pd.Series(arr_target).rank(method="average").values / (n + 1.0)
    mirrored_q = np.clip(1.0 - ranks, 0.0, 1.0)
    return np.quantile(arr_ref, mirrored_q)

def add_domain_fe(df_in):
    df = df_in[cols11].copy()
    df["is_x8_zero"] = (df["X8"] <= 0).astype(np.float32)
    df["is_x9_zero"] = (df["X9"] <= 0).astype(np.float32)
    df["x9_per_x10"] = df["X9"] / (df["X10"] + 1.0)
    df["x8_per_x9"]  = df["X8"] / (df["X9"] + 1.0)
    df["x10_per_x11"] = df["X10"] / (df["X11"] + 1.0)
    df["x2_per_x1"]  = df["X2"] / (df["X1"] + 1.0)
    return df

# Create Quantile-Mirrored Test (X10 & X11 inverted to match Train's negative X10/X11 semantics!)
te_qm = te[cols11].copy()
te_qm["X10"] = quantile_mirror(tr["X10"].values, te["X10"].values)
te_qm["X11"] = quantile_mirror(tr["X11"].values, te["X11"].values)

# Also create Quantile-Mirrored Train (X10 & X11 inverted in Train so Train matches Test's positive X10/X11!)
tr_qm = tr[cols11].copy()
tr_qm["X10"] = quantile_mirror(tr["X10"].values, tr["X10"].values)
tr_qm["X11"] = quantile_mirror(tr["X11"].values, tr["X11"].values)

X_tr_raw = tr[cols11].copy()
X_te_qm_raw = te_qm[cols11].copy()

X_tr_fe = add_domain_fe(tr)
X_te_qm_fe = add_domain_fe(te_qm)

X_tr_c6 = tr[core6].copy()
X_te_qm_c6 = te_qm[core6].copy()

X_tr_mono = tr_qm[cols11].copy()
X_te_orig = te[cols11].copy()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
out_df = pd.DataFrame({"ID": te["ID"].astype(np.int32).values})

# ==============================================================================
# TRACK 1: 45k Raw 11-Feature Non-Linear Zoo (LGBM + XGB + CB + RF + ET) -> Predict QM Test!
# ==============================================================================
print("\n[TRACK 1] 45k 11-Feat Non-Linear Ensemble -> Quantile-Mirror X10/X11 Test")
preds_t1 = {k: np.zeros(len(te)) for k in ("lgb", "xgb", "cb", "rf", "et")}
oofs_t1  = {k: np.zeros(len(tr)) for k in ("lgb", "xgb", "cb", "rf", "et")}

for fold, (ti, vi) in enumerate(skf.split(X_tr_raw, y_tr)):
    Xt, yt = X_tr_raw.iloc[ti], y_tr[ti]
    Xv, yv = X_tr_raw.iloc[vi], y_tr[vi]

    m_lgb = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    m_lgb.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    oofs_t1["lgb"][vi] = m_lgb.predict_proba(Xv)[:, 1]
    preds_t1["lgb"] += m_lgb.predict_proba(X_te_qm_raw)[:, 1] / 5.0

    m_xgb = xgb.XGBClassifier(n_estimators=700, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, eval_metric="auc", early_stopping_rounds=50, random_state=SEED+fold, n_jobs=-1)
    m_xgb.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    oofs_t1["xgb"][vi] = m_xgb.predict_proba(Xv)[:, 1]
    preds_t1["xgb"] += m_xgb.predict_proba(X_te_qm_raw)[:, 1] / 5.0

    m_cb = CatBoostClassifier(iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    m_cb.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=60, verbose=False)
    oofs_t1["cb"][vi] = m_cb.predict_proba(Xv)[:, 1]
    preds_t1["cb"] += m_cb.predict_proba(X_te_qm_raw)[:, 1] / 5.0

    m_rf = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=15, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    m_rf.fit(Xt, yt)
    oofs_t1["rf"][vi] = m_rf.predict_proba(Xv)[:, 1]
    preds_t1["rf"] += m_rf.predict_proba(X_te_qm_raw)[:, 1] / 5.0

    m_et = ExtraTreesClassifier(n_estimators=300, max_depth=16, min_samples_leaf=10, max_features="sqrt", random_state=SEED+fold, n_jobs=-1)
    m_et.fit(Xt, yt)
    oofs_t1["et"][vi] = m_et.predict_proba(Xv)[:, 1]
    preds_t1["et"] += m_et.predict_proba(X_te_qm_raw)[:, 1] / 5.0

for k in preds_t1:
    print(f"  T1_{k:<3s} OOF AUC = {roc_auc_score(y_tr, oofs_t1[k]):.5f}")
    out_df[f"t1_qm_{k}"] = preds_t1[k].astype(np.float32)
out_df["t1_qm_ens"] = (0.25*preds_t1["cb"] + 0.25*preds_t1["lgb"] + 0.25*preds_t1["xgb"] + 0.15*preds_t1["rf"] + 0.10*preds_t1["et"]).astype(np.float32)

# ==============================================================================
# TRACK 2: 45k Core-6 ONLY (X5, X7, X8, X9, X10, X11) Non-Linear GBDT -> QM Test!
# ==============================================================================
print("\n[TRACK 2] 45k Core-6 ONLY Non-Linear Ensemble -> Quantile-Mirror X10/X11 Test")
p_c6_lgb, p_c6_cb, p_c6_xgb = np.zeros(len(te)), np.zeros(len(te)), np.zeros(len(te))
o_c6 = np.zeros(len(tr))
for fold, (ti, vi) in enumerate(skf.split(X_tr_c6, y_tr)):
    Xt, yt, Xv, yv = X_tr_c6.iloc[ti], y_tr[ti], X_tr_c6.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, subsample=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    p_c6_lgb += ml.predict_proba(X_te_qm_c6)[:, 1] / 5.0

    mx = xgb.XGBClassifier(n_estimators=700, learning_rate=0.03, max_depth=6, subsample=0.8, min_child_weight=20, eval_metric="auc", early_stopping_rounds=50, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    p_c6_xgb += mx.predict_proba(X_te_qm_c6)[:, 1] / 5.0

    mc = CatBoostClassifier(iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=60, verbose=False)
    p_c6_cb += mc.predict_proba(X_te_qm_c6)[:, 1] / 5.0
    o_c6[vi] = (ml.predict_proba(Xv)[:, 1] + mx.predict_proba(Xv)[:, 1] + mc.predict_proba(Xv)[:, 1]) / 3.0

print(f"  T2_Core6_Ens OOF AUC = {roc_auc_score(y_tr, o_c6):.5f}")
out_df["t2_c6_qm_lgb"] = p_c6_lgb.astype(np.float32)
out_df["t2_c6_qm_xgb"] = p_c6_xgb.astype(np.float32)
out_df["t2_c6_qm_cb"]  = p_c6_cb.astype(np.float32)
out_df["t2_c6_qm_ens"] = ((p_c6_lgb + p_c6_xgb + p_c6_cb) / 3.0).astype(np.float32)

# ==============================================================================
# TRACK 3: 45k Monotonic-Constrained GBDT (Sign-Aligned Train -> Raw Original Test!)
# ==============================================================================
print("\n[TRACK 3] 45k Sign-Aligned Monotonic GBDT (X8+,X9+,X10+,X11+,X5-,X7-) -> Raw Test")
# cols11 = X1..X11 -> constraints: X5=-1, X7=-1, X8=+1, X9=+1, X10=+1, X11=+1
mono = [0, 0, 0, 0, -1, 0, -1, 1, 1, 1, 1]
p_m_lgb, p_m_xgb = np.zeros(len(te)), np.zeros(len(te))
o_m = np.zeros(len(tr))
for fold, (ti, vi) in enumerate(skf.split(X_tr_mono, y_tr)):
    Xt, yt, Xv, yv = X_tr_mono.iloc[ti], y_tr[ti], X_tr_mono.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, monotone_constraints=mono, subsample=0.8, colsample_bytree=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    p_m_lgb += ml.predict_proba(X_te_orig)[:, 1] / 5.0

    mx = xgb.XGBClassifier(n_estimators=700, learning_rate=0.03, max_depth=6, monotone_constraints=tuple(mono), subsample=0.8, colsample_bytree=0.8, min_child_weight=20, eval_metric="auc", early_stopping_rounds=50, random_state=SEED+fold, n_jobs=-1)
    mx.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    p_m_xgb += mx.predict_proba(X_te_orig)[:, 1] / 5.0
    o_m[vi] = 0.5 * (ml.predict_proba(Xv)[:, 1] + mx.predict_proba(Xv)[:, 1])

print(f"  T3_Mono_Ens OOF AUC = {roc_auc_score(y_tr, o_m):.5f}")
out_df["t3_mono_lgb"] = p_m_lgb.astype(np.float32)
out_df["t3_mono_xgb"] = p_m_xgb.astype(np.float32)
out_df["t3_mono_ens"] = (0.5*p_m_lgb + 0.5*p_m_xgb).astype(np.float32)

# ==============================================================================
# TRACK 4: 45k Domain-FE GBDT -> QM Test!
# ==============================================================================
print("\n[TRACK 4] 45k Domain-FE Non-Linear GBDT -> QM Test")
p_fe_cb, p_fe_lgb = np.zeros(len(te)), np.zeros(len(te))
o_fe = np.zeros(len(tr))
for fold, (ti, vi) in enumerate(skf.split(X_tr_fe, y_tr)):
    Xt, yt, Xv, yv = X_tr_fe.iloc[ti], y_tr[ti], X_tr_fe.iloc[vi], y_tr[vi]
    ml = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, min_child_samples=40, random_state=SEED+fold, n_jobs=-1, verbose=-1)
    ml.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    p_fe_lgb += ml.predict_proba(X_te_qm_fe)[:, 1] / 5.0

    mc = CatBoostClassifier(iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, eval_metric="AUC", random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=60, verbose=False)
    p_fe_cb += mc.predict_proba(X_te_qm_fe)[:, 1] / 5.0
    o_fe[vi] = 0.5 * (ml.predict_proba(Xv)[:, 1] + mc.predict_proba(Xv)[:, 1])

print(f"  T4_FE_Ens OOF AUC = {roc_auc_score(y_tr, o_fe):.5f}")
out_df["t4_fe_qm_ens"] = (0.5*p_fe_lgb + 0.5*p_fe_cb).astype(np.float32)

# ==============================================================================
# TRACK 5: Plan C — High-Confidence Semi-Supervised Tree Distillation on Test
# ==============================================================================
print("\n[TRACK 5] Plan C: High-Confidence Semi-Supervised Tree Distillation on Test")
def zstd(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-8)

sc30 = zstd(
    zstd(np.sqrt(np.clip(te["X10"].values, 0, None)))
    + 0.4 * zstd(np.sqrt(np.clip(te["X11"].values, 0, None)))
    + 0.5 * zstd(np.sqrt(np.clip(te["X8"].values, 0, None)))
    + 0.5 * zstd(np.sqrt(np.clip(te["X9"].values, 0, None)))
    - 0.25 * zstd(te["X5"].values)
    - 0.25 * zstd(te["X7"].values)
)
hi_mask = sc30 >= np.quantile(sc30, 0.82)  # Top 18% confident positive
lo_mask = sc30 <= np.quantile(sc30, 0.45)  # Bottom 45% confident negative
conf_idx = np.where(hi_mask | lo_mask)[0]
y_pseudo = (sc30[conf_idx] >= np.quantile(sc30, 0.82)).astype(int)

X_dist = te[cols11].copy()
p_dist = np.zeros(len(te))
skf_d = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for fold, (ti, vi) in enumerate(skf_d.split(X_dist.iloc[conf_idx], y_pseudo)):
    Xt, yt = X_dist.iloc[conf_idx[ti]], y_pseudo[ti]
    mc = CatBoostClassifier(iterations=400, learning_rate=0.04, depth=5, l2_leaf_reg=8.0, random_seed=SEED+fold, verbose=0)
    mc.fit(Xt, yt, verbose=False)
    mr = ExtraTreesClassifier(n_estimators=250, max_depth=10, min_samples_leaf=10, random_state=SEED+fold, n_jobs=-1)
    mr.fit(Xt, yt)
    p_dist += (0.5*mc.predict_proba(X_dist)[:, 1] + 0.5*mr.predict_proba(X_dist)[:, 1]) / 5.0

out_df["t5_distill_test"] = p_dist.astype(np.float32)

out_path = "/kaggle/working/exp025b_test_probs.parquet"
out_df.to_parquet(out_path, index=False)
print(f"\n[DONE] Saved {out_path} shape={out_df.shape} in {time.time()-T0:.1f}s (ZERO CSV!)")
