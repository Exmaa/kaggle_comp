#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_021: Full Theoretical Parameter Optimization + Imbalanced Theory
#           for XGBoost (7 Tuned Variants) & CatBoost (7 Tuned Variants)
# ==============================================================================
# STRICTLY NON-SUBMISSION (Kaggle Cloud Private Kernel)
# 100% Apache Parquet Output (ZERO CSV files written)
# Bit-Exact 5-Fold Stratified CV (SHA-256 prefix: feb32c5146ef34de)
# ==============================================================================

import base64
import gc
import hashlib
import math
import os
import time
import warnings
import zlib

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    HAS_IMBLEARN = True
except Exception:
    HAS_IMBLEARN = False

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 1581
np.random.seed(SEED)
T0_GLOBAL = time.time()
N_CPUS = max(1, os.cpu_count() or 4)
XGB_MAJOR = int(xgb.__version__.split(".")[0])

print(f"[INIT] EXP_021 | CPUs={N_CPUS} | XGB={xgb.__version__} | ImbLearn={HAS_IMBLEARN}", flush=True)

# ------------------------------------------------------------------------------
# 1. Load Data & Bit-Exact CV Folds
# ------------------------------------------------------------------------------
EMBEDDED_FOLDS_B64 = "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"
EXPECTED_FOLD_HASH = "feb32c5146ef34de"

def load_kaggle_data():
    tr_path, te_path = None, None
    for root, _, files in os.walk("/kaggle/input"):
        for f in files:
            fl = f.lower()
            if ("training_data" in fl or fl in ("train.csv", "train.parquet")) and tr_path is None:
                tr_path = os.path.join(root, f)
            if ("testing_data" in fl or fl in ("test.csv", "test.parquet")) and te_path is None:
                te_path = os.path.join(root, f)
    assert tr_path and te_path, f"Missing train/test in /kaggle/input! tr={tr_path}, te={te_path}"
    train = pd.read_parquet(tr_path) if tr_path.endswith(".parquet") else pd.read_csv(tr_path)
    test = pd.read_parquet(te_path) if te_path.endswith(".parquet") else pd.read_csv(te_path)
    train = train.sort_values("ID").reset_index(drop=True)
    test = test.sort_values("ID").reset_index(drop=True)

    raw_str = zlib.decompress(base64.b64decode(EMBEDDED_FOLDS_B64)).decode("ascii")
    got_hash = hashlib.sha256(raw_str.encode("ascii")).hexdigest()[:16]
    assert got_hash == EXPECTED_FOLD_HASH, f"Fold hash mismatch: {got_hash}"
    folds = np.array([int(ch) for ch in raw_str], dtype=np.int32)
    assert len(folds) == len(train)
    print(f"[DATA] Train={train.shape} | Test={test.shape} | FoldHash={got_hash} | Prior={train['Y'].mean():.5f}", flush=True)
    return train, test, folds

train_raw, test_raw, folds = load_kaggle_data()
y_all = train_raw["Y"].values.astype(np.int32)
id_train = train_raw["ID"].values
id_test = test_raw["ID"].values
PI_PRIOR = float(y_all.mean())
NEG_POS_RATIO = float((y_all == 0).sum() / max(1, (y_all == 1).sum()))  # ~4.35587

# ------------------------------------------------------------------------------
# 2. FE v6.1 (Domain-Accurate: X4/X5/X7 Continuous Proportions + Zero-Inflation
#    + Ratios + Log1p + Non-Linear Interactions + Strictly In-Fold Prototype/KNN)
# ------------------------------------------------------------------------------
def build_fe_static(df_in):
    df = df_in.drop(columns=[c for c in ["ID", "Y"] if c in df_in.columns]).copy()
    raw_cols = [f"X{i}" for i in range(1, 12)]
    for c in raw_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)

    x1, x2, x3, x4, x5 = df["X1"], df["X2"], df["X3"], df["X4"], df["X5"]
    x6, x7, x8, x9, x10, x11 = df["X6"], df["X7"], df["X8"], df["X9"], df["X10"], df["X11"]

    # Zero-inflation & Billing regime indicators
    df["is_x8_zero"] = (x8 <= 0).astype(np.float32)
    df["is_x9_zero"] = (x9 <= 0).astype(np.float32)
    df["is_x8_pos_x9_zero"] = ((x8 > 0) & (x9 <= 0)).astype(np.float32)
    df["is_x1_zero"] = (x1 <= 0).astype(np.float32)
    df["is_x6_zero"] = (x6 <= 0).astype(np.float32)
    df["is_x10_lt_x11"] = (x10 < x11).astype(np.float32)
    df["is_x5_one"] = (x5 >= 0.9999).astype(np.float32)
    df["is_x7_one"] = (x7 >= 0.9999).astype(np.float32)
    df["zero_count_raw"] = (df[raw_cols] <= 0).sum(axis=1).astype(np.float32)

    # Log1p transforms for heavy-tailed continuous features
    for c in ["X1", "X2", "X3", "X6", "X8", "X9", "X10", "X11"]:
        df[f"log1p_{c}"] = np.log1p(np.clip(df[c].values, 0.0, None)).astype(np.float32)

    # Domain Behavioral Ratios & Differences
    df["ratio_x8_x9"] = (x8 / (x9 + 1.0)).astype(np.float32)
    df["ratio_x9_x8"] = (x9 / (x8 + 1.0)).astype(np.float32)
    df["diff_x8_x9"] = (x8 - x9).astype(np.float32)
    df["sum_x8_x9"] = (x8 + x9).astype(np.float32)
    df["prod_log_x8_x9"] = (df["log1p_X8"] * df["log1p_X9"]).astype(np.float32)

    df["ratio_x1_x2"] = (x1 / (x2 + 1.0)).astype(np.float32)
    df["ratio_x2_x1"] = (x2 / (x1 + 1.0)).astype(np.float32)
    df["ratio_x2_x3"] = (x2 / (x3 + 1.0)).astype(np.float32)
    df["ratio_x1_x3"] = (x1 / (x3 + 1.0)).astype(np.float32)
    df["ratio_x6_x2"] = (x6 / (x2 + 1.0)).astype(np.float32)
    df["ratio_x6_x1"] = (x6 / (x1 + 1.0)).astype(np.float32)
    df["ratio_x10_x11"] = (x10 / (x11 + 1.0)).astype(np.float32)
    df["diff_x10_x11"] = (x10 - x11).astype(np.float32)
    df["ratio_x8_x1"] = (x8 / (x1 + 1.0)).astype(np.float32)
    df["ratio_x8_x2"] = (x8 / (x2 + 1.0)).astype(np.float32)
    df["ratio_x9_x2"] = (x9 / (x2 + 1.0)).astype(np.float32)
    df["ratio_x8_x10"] = (x8 / (x10 + 1.0)).astype(np.float32)
    df["ratio_x9_x10"] = (x9 / (x10 + 1.0)).astype(np.float32)

    # Proportions & Interactions (X4, X5, X7 are continuous in [0,1])
    df["prod_x4_x5"] = (x4 * x5).astype(np.float32)
    df["prod_x4_x7"] = (x4 * x7).astype(np.float32)
    df["prod_x5_x7"] = (x5 * x7).astype(np.float32)
    df["mean_prop_457"] = ((x4 + x5 + x7) / 3.0).astype(np.float32)
    df["x4_x_logx8"] = (x4 * df["log1p_X8"]).astype(np.float32)
    df["x5_x_logx8"] = (x5 * df["log1p_X8"]).astype(np.float32)
    df["x7_x_logx8"] = (x7 * df["log1p_X8"]).astype(np.float32)
    df["x4_x_logx2"] = (x4 * df["log1p_X2"]).astype(np.float32)
    df["log_x1_x8"] = (df["log1p_X1"] * df["log1p_X8"]).astype(np.float32)
    df["log_x2_x8"] = (df["log1p_X2"] * df["log1p_X8"]).astype(np.float32)
    df["log_x6_x8"] = (df["log1p_X6"] * df["log1p_X8"]).astype(np.float32)
    df["log_x10_x8"] = (df["log1p_X10"] * df["log1p_X8"]).astype(np.float32)

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return df

X_tr_st = build_fe_static(train_raw)
X_te_st = build_fe_static(test_raw)

KNN_COLS = [
    "log1p_X1", "log1p_X2", "log1p_X3", "X4", "X5",
    "log1p_X6", "X7", "log1p_X8", "log1p_X9", "log1p_X10", "log1p_X11",
    "is_x8_zero", "is_x9_zero", "ratio_x8_x9", "ratio_x2_x1",
]

print(f"[FE] Built {X_tr_st.shape[1]} static features. Adding strictly in-fold Prototype/KNN density...", flush=True)
FOLD_DATA = {}
for f_id in range(1, 6):
    tr_idx = np.where(folds != f_id)[0]
    va_idx = np.where(folds == f_id)[0]
    y_tr, y_va = y_all[tr_idx], y_all[va_idx]

    sc = StandardScaler()
    Z_tr = sc.fit_transform(X_tr_st.iloc[tr_idx][KNN_COLS].values).astype(np.float32)
    Z_va = sc.transform(X_tr_st.iloc[va_idx][KNN_COLS].values).astype(np.float32)
    Z_te = sc.transform(X_te_st[KNN_COLS].values).astype(np.float32)

    c0 = Z_tr[y_tr == 0].mean(axis=0, keepdims=True)
    c1 = Z_tr[y_tr == 1].mean(axis=0, keepdims=True)
    nn = NearestNeighbors(n_neighbors=31, algorithm="brute", metric="euclidean", n_jobs=-1)
    nn.fit(Z_tr)
    d_tr, i_tr = nn.kneighbors(Z_tr)
    d_va, i_va = nn.kneighbors(Z_va, n_neighbors=30)
    d_te, i_te = nn.kneighbors(Z_te, n_neighbors=30)

    def pack_extra(Z, d_m, pos_r):
        d0 = np.linalg.norm(Z - c0, axis=1).astype(np.float32)
        d1 = np.linalg.norm(Z - c1, axis=1).astype(np.float32)
        return np.column_stack([d0, d1, d1 / (d0 + 1e-5), d_m, pos_r]).astype(np.float32)

    ex_tr = pack_extra(Z_tr, d_tr[:, 1:].mean(axis=1), y_tr[i_tr[:, 1:]].mean(axis=1))
    ex_va = pack_extra(Z_va, d_va.mean(axis=1), y_tr[i_va].mean(axis=1))
    ex_te = pack_extra(Z_te, d_te.mean(axis=1), y_tr[i_te].mean(axis=1))

    FOLD_DATA[f_id] = {
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "y_tr": y_tr,
        "y_va": y_va,
        "X_tr": np.hstack([X_tr_st.iloc[tr_idx].values, ex_tr]).astype(np.float32),
        "X_va": np.hstack([X_tr_st.iloc[va_idx].values, ex_va]).astype(np.float32),
        "X_te": np.hstack([X_te_st.values, ex_te]).astype(np.float32),
    }

FEAT_NAMES = list(X_tr_st.columns) + ["dist_c0", "dist_c1", "dist_ratio_c1_c0", "knn30_mean_dist", "knn30_pos_rate"]
IDX_Z8 = FEAT_NAMES.index("is_x8_zero")
print(f"[FE] 5-Fold matrices ready: {len(FEAT_NAMES)} features total.", flush=True)

# Inner split on Fold 1 for fast leak-free HPO (ZERO outer validation leakage!)
fc1 = FOLD_DATA[1]
sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + 21)
IN_TR, IN_VA = next(sss_in.split(np.zeros(len(fc1["y_tr"])), fc1["y_tr"]))
X_IN_TR, y_IN_TR = fc1["X_tr"][IN_TR], fc1["y_tr"][IN_TR]
X_IN_VA, y_IN_VA = fc1["X_tr"][IN_VA], fc1["y_tr"][IN_VA]

# ------------------------------------------------------------------------------
# 3. Calibration, Imbalanced & Evaluation Utilities
# ------------------------------------------------------------------------------
def clip_p(p):
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)

def prior_shift_from_spw(p, spw):
    if abs(spw - 1.0) < 1e-6:
        return clip_p(p)
    return expit(logit(clip_p(p)) - math.log(spw))

def bayes_prior_shift(p_bal, pi_target=PI_PRIOR, pi_train=0.5):
    shift = math.log((pi_target / (1.0 - pi_target)) / (pi_train / (1.0 - pi_train)))
    return expit(logit(clip_p(p_bal)) + shift)

def fit_platt(scores, y):
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    lr.fit(np.asarray(scores, dtype=np.float64).reshape(-1, 1), y)
    return lr

def apply_platt(lr, scores):
    return lr.predict_proba(np.asarray(scores, dtype=np.float64).reshape(-1, 1))[:, 1]

def ece_score(y, p, n_bins=15):
    pc = clip_p(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (pc >= edges[b]) & (pc < edges[b + 1] if b < n_bins - 1 else pc <= edges[b + 1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(pc[m].mean() - y[m].mean())
    return float(ece)

def best_ba_thresh(y, p):
    qs = np.linspace(0.08, 0.45, 75)
    bt, bba = PI_PRIOR, 0.0
    for t in qs:
        ba = balanced_accuracy_score(y, (p >= t).astype(np.int32))
        if ba > bba:
            bba, bt = ba, t
    return bt, bba

def nested_ba_oof(y, oof_p):
    preds = np.zeros_like(y)
    for f in range(1, 6):
        t_opt, _ = best_ba_thresh(y[folds != f], oof_p[folds != f])
        preds[folds == f] = (oof_p[folds == f] >= t_opt).astype(np.int32)
    return float(balanced_accuracy_score(y, preds))

def stratum_smote(X, y, ratio=0.55, seed_i=SEED):
    if not HAS_IMBLEARN:
        return X, y
    z8 = (X[:, IDX_Z8] > 0.5).astype(np.int32)
    Xs, ys = [], []
    for s_val in (0, 1):
        m = (z8 == s_val)
        Xm, ym = X[m], y[m]
        n_pos = int(ym.sum())
        n_neg = int((ym == 0).sum())
        target_pos = int(min(n_neg, max(n_pos, round(n_neg * ratio))))
        if n_pos >= 10 and target_pos > n_pos:
            sm = SMOTE(sampling_strategy={1: target_pos}, k_neighbors=5, random_state=seed_i + s_val)
            Xr, yr = sm.fit_resample(Xm, ym)
            Xs.append(Xr.astype(np.float32))
            ys.append(yr.astype(np.int32))
        else:
            Xs.append(Xm.astype(np.float32))
            ys.append(ym.astype(np.int32))
    return np.vstack(Xs), np.concatenate(ys)

def sample_bal_1to1(X, y, seed_i):
    r = np.random.RandomState(seed_i)
    pos_i = np.where(y == 1)[0]
    neg_i = np.where(y == 0)[0]
    neg_sel = r.choice(neg_i, size=len(pos_i), replace=False)
    idx = np.concatenate([pos_i, neg_sel])
    r.shuffle(idx)
    return X[idx], y[idx]

def make_xgb_focal_obj(alpha=0.35, gamma=1.5):
    def focal_obj(y_true, y_pred):
        # Exact 1st & 2nd derivative of Alpha-Balanced Focal Loss wrt raw margin z
        p = expit(y_pred)
        pt = np.where(y_true == 1, p, 1.0 - p)
        at = np.where(y_true == 1, alpha, 1.0 - alpha)
        pt_c = np.clip(pt, 1e-6, 1.0 - 1e-6)
        mod = (1.0 - pt_c) ** gamma
        # Gradient wrt z
        grad_bce = p - y_true
        grad = at * (mod * grad_bce - gamma * ((1.0 - pt_c) ** (gamma - 1.0)) * pt_c * np.log(pt_c) * np.where(y_true == 1, -(1.0 - p), p))
        # Positive-definite Gauss-Newton / stabilized Hessian
        hess_bce = np.maximum(p * (1.0 - p), 1e-6)
        hess = np.maximum(at * mod * hess_bce * (1.0 + gamma * (1.0 - pt_c)), 1e-5)
        return grad, hess
    return focal_obj

OOF_DICT = {}
TEST_DICT = {}
SUMMARY_ROWS = []
HPO_LOG = []

def register(name, engine, imb_method, oof_p, test_p, elapsed, params_str):
    oc, tc = clip_p(oof_p), clip_p(test_p)
    OOF_DICT[name] = oc
    TEST_DICT[name] = tc
    f_aucs = [roc_auc_score(y_all[folds == f], oc[folds == f]) for f in range(1, 6)]
    auc_v = float(roc_auc_score(y_all, oc))
    sd_v = float(np.std(f_aucs, ddof=1))
    pr_v = float(average_precision_score(y_all, oc))
    br_v = float(brier_score_loss(y_all, oc))
    ll_v = float(log_loss(y_all, oc))
    ec_v = ece_score(y_all, oc)
    ba_n = nested_ba_oof(y_all, oc)
    ba_p = float(balanced_accuracy_score(y_all, (oc >= PI_PRIOR).astype(np.int32)))
    t_vtx = float(np.quantile(oc, 1.0 - 0.1334))
    ba_v = float(balanced_accuracy_score(y_all, (oc >= t_vtx).astype(np.int32)))
    ks_v = float(ks_2samp(oc, tc).statistic)
    SUMMARY_ROWS.append({
        "Model": name, "Engine": engine, "Imbalance_Theory": imb_method,
        "OOF_AUC": auc_v, "Fold_SD": sd_v, "PR_AUC": pr_v, "Brier": br_v,
        "LogLoss": ll_v, "ECE": ec_v, "BA_Nested": ba_n, "BA_Prior": ba_p,
        "BA_Vertex1334": ba_v, "Mean_Prob": float(oc.mean()), "OOF_Test_KS": ks_v,
        "Train_Sec": float(elapsed), "Best_Params": params_str[:400],
    })
    print(
        f"[DONE] {name:<30s} | AUC={auc_v:.5f} +-{sd_v:.5f} | Brier={br_v:.5f} | "
        f"ECE={ec_v:.4f} | BA_Nest={ba_n:.5f} | KS={ks_v:.4f} | {elapsed:.1f}s",
        flush=True,
    )

# ==============================================================================
# PART A: FULL THEORETICAL XGBOOST OPTIMIZATION + IMBALANCED THEORY (7 VARIANTS)
# ==============================================================================
print("\n" + "=" * 78, flush=True)
print("[PART A] XGBoost Full-Parameter Optuna TPE (30 Trials) + 7 Imbalanced Variants", flush=True)
print("=" * 78, flush=True)

def xgb_base_objective(trial):
    gp = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "grow_policy": gp,
        "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.065, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 45.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 4.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 40.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.58, 0.98),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.98),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.55, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.55, 1.0),
        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, NEG_POS_RATIO),
        "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 8.0),
        "n_estimators": 1400,
        "early_stopping_rounds": 60,
        "n_jobs": N_CPUS,
        "random_state": SEED + trial.number,
    }
    if gp == "depthwise":
        params["max_depth"] = trial.suggest_int("max_depth", 3, 8)
    else:
        params["max_depth"] = 0
        params["max_leaves"] = trial.suggest_int("max_leaves", 15, 96)

    clf = xgb.XGBClassifier(**params)
    clf.fit(X_IN_TR, y_IN_TR, eval_set=[(X_IN_VA, y_IN_VA)], verbose=False)
    p_va = clf.predict_proba(X_IN_VA)[:, 1]
    auc = float(roc_auc_score(y_IN_VA, p_va))
    HPO_LOG.append({"Engine": "XGBoost", "Study": "FullSpace_SPW_MaxDelta", "Trial": trial.number, "Inner_AUC": auc, "Params": str(trial.params)})
    return auc

t0 = time.time()
study_xgb = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
study_xgb.optimize(xgb_base_objective, n_trials=28, show_progress_bar=False)
top3_xgb_trials = sorted(study_xgb.trials, key=lambda t: t.value if t.value is not None else -1.0, reverse=True)[:3]
print(f"[XGB HPO] Best Inner AUC={study_xgb.best_value:.5f} in {time.time()-t0:.1f}s | Params={study_xgb.best_params}", flush=True)

def build_xgb_params(raw_p, seed_offset=0, override=None):
    p = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "n_estimators": 2000,
        "early_stopping_rounds": 80,
        "n_jobs": N_CPUS,
        "random_state": SEED + seed_offset,
    }
    p.update(raw_p)
    if p.get("grow_policy") == "lossguide":
        p["max_depth"] = 0
    if override:
        p.update(override)
    return p

# --- XGB_1: Full-Space Optuna Top-3 T+E (SPW + MaxDeltaStep + Analytical Prior Shift) ---
for rank_i, tr_obj in enumerate(top3_xgb_trials, start=1):
    t0 = time.time()
    spw_val = float(tr_obj.params["scale_pos_weight"])
    oof_p, test_p = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        fc = FOLD_DATA[f_id]
        clf = xgb.XGBClassifier(**build_xgb_params(tr_obj.params, seed_offset=f_id * 13 + rank_i))
        clf.fit(fc["X_tr"], fc["y_tr"], eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
        oof_p[fc["va_idx"]] = prior_shift_from_spw(clf.predict_proba(fc["X_va"])[:, 1], spw_val)
        test_p += prior_shift_from_spw(clf.predict_proba(fc["X_te"])[:, 1], spw_val) / 5.0
    register(f"XGB_1_FullOpt_SPW_TE{rank_i}", "XGBoost", f"SPW={spw_val:.2f}+MaxDelta", oof_p, test_p, time.time() - t0, str(tr_obj.params))

best_xgb_p = study_xgb.best_params

# --- XGB_2: Custom Exact Focal Loss (Tuned alpha & gamma + Full-Space Optuna Params) ---
t0 = time.time()
focal_grid = [(0.25, 1.0), (0.35, 1.5), (0.45, 2.0), (0.50, 1.0)]
best_fg, best_fa = (0.35, 1.5), -1.0
for ti, (a_v, g_v) in enumerate(focal_grid):
    p_f = build_xgb_params(best_xgb_p, seed_offset=200 + ti, override={"objective": make_xgb_focal_obj(a_v, g_v), "scale_pos_weight": 1.0, "max_delta_step": 2.0, "n_estimators": 1000})
    clf = xgb.XGBClassifier(**p_f)
    clf.fit(X_IN_TR, y_IN_TR, eval_set=[(X_IN_VA, y_IN_VA)], verbose=False)
    auc_in = float(roc_auc_score(y_IN_VA, clf.predict(X_IN_VA, output_margin=True)))
    HPO_LOG.append({"Engine": "XGBoost", "Study": "FocalLoss", "Trial": ti, "Inner_AUC": auc_in, "Params": f"alpha={a_v},gamma={g_v}"})
    if auc_in > best_fa:
        best_fa, best_fg = auc_in, (a_v, g_v)

oof_x2, test_x2 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    p_f = build_xgb_params(best_xgb_p, seed_offset=250 + f_id, override={"objective": make_xgb_focal_obj(best_fg[0], best_fg[1]), "scale_pos_weight": 1.0, "max_delta_step": 2.0})
    clf = xgb.XGBClassifier(**p_f)
    clf.fit(fc["X_tr"], fc["y_tr"], eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
    pl = fit_platt(clf.predict(fc["X_tr"], output_margin=True), fc["y_tr"])
    oof_x2[fc["va_idx"]] = apply_platt(pl, clf.predict(fc["X_va"], output_margin=True))
    test_x2 += apply_platt(pl, clf.predict(fc["X_te"], output_margin=True)) / 5.0
register("XGB_2_FullOpt_FocalLoss", "XGBoost", f"Focal(a={best_fg[0]},g={best_fg[1]})", oof_x2, test_x2, time.time() - t0, f"alpha={best_fg[0]},gamma={best_fg[1]}")

# --- XGB_3: Effective Number of Samples (Cui et al. CVPR 2019, tuned beta) ---
t0 = time.time()
best_beta, best_ba_in = 0.9999, -1.0
n0_in, n1_in = int((y_IN_TR == 0).sum()), int((y_IN_TR == 1).sum())
for ti, beta_v in enumerate([0.999, 0.9995, 0.9999, 0.99995]):
    w0 = (1.0 - beta_v) / (1.0 - (beta_v ** n0_in))
    w1 = (1.0 - beta_v) / (1.0 - (beta_v ** n1_in))
    eff_spw = w1 / w0
    clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=300 + ti, override={"scale_pos_weight": eff_spw, "n_estimators": 1200}))
    clf.fit(X_IN_TR, y_IN_TR, eval_set=[(X_IN_VA, y_IN_VA)], verbose=False)
    auc_in = float(roc_auc_score(y_IN_VA, clf.predict_proba(X_IN_VA)[:, 1]))
    HPO_LOG.append({"Engine": "XGBoost", "Study": "EffectiveNum", "Trial": ti, "Inner_AUC": auc_in, "Params": f"beta={beta_v},eff_spw={eff_spw:.3f}"})
    if auc_in > best_ba_in:
        best_ba_in, best_beta = auc_in, beta_v

oof_x3, test_x3 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    n0_f, n1_f = int((fc["y_tr"] == 0).sum()), int((fc["y_tr"] == 1).sum())
    eff_spw = ((1.0 - best_beta) / (1.0 - best_beta ** n1_f)) / ((1.0 - best_beta) / (1.0 - best_beta ** n0_f))
    clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=350 + f_id, override={"scale_pos_weight": eff_spw}))
    clf.fit(fc["X_tr"], fc["y_tr"], eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
    oof_x3[fc["va_idx"]] = prior_shift_from_spw(clf.predict_proba(fc["X_va"])[:, 1], eff_spw)
    test_x3 += prior_shift_from_spw(clf.predict_proba(fc["X_te"])[:, 1], eff_spw) / 5.0
register("XGB_3_FullOpt_EffectiveNum", "XGBoost", f"EffectiveNum(beta={best_beta})", oof_x3, test_x3, time.time() - t0, f"beta={best_beta}")

# --- XGB_4: Full-Space Optuna EasyEnsemble 1:1 (M=10 Balanced Bags + Bayes Prior Shift) ---
t0 = time.time()
oof_x4, test_x4 = np.zeros(len(y_all)), np.zeros(len(id_test))
n_bags_x4 = 10
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    va_b, te_b = [], []
    pi_f = float(fc["y_tr"].mean())
    for b in range(n_bags_x4):
        Xb, yb = sample_bal_1to1(fc["X_tr"], fc["y_tr"], SEED + 400 + f_id * 31 + b)
        clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=400 + f_id * 31 + b, override={"scale_pos_weight": 1.0, "max_delta_step": 0.0}))
        clf.fit(Xb, yb, eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
        va_b.append(bayes_prior_shift(clf.predict_proba(fc["X_va"])[:, 1], pi_f, 0.5))
        te_b.append(bayes_prior_shift(clf.predict_proba(fc["X_te"])[:, 1], pi_f, 0.5))
    oof_x4[fc["va_idx"]] = np.mean(va_b, axis=0)
    test_x4 += np.mean(te_b, axis=0) / 5.0
register("XGB_4_FullOpt_EasyEns_10Bags", "XGBoost", "EasyEnsemble_1to1_M10", oof_x4, test_x4, time.time() - t0, f"M={n_bags_x4} + best_xgb_p")

# --- XGB_5: Stratum-Locked SMOTE-NC + Full-Space Optuna XGB (Tuned Ratio) ---
if HAS_IMBLEARN:
    t0 = time.time()
    best_sr, best_sa = 0.45, -1.0
    for ti, sr in enumerate([0.35, 0.50, 0.70]):
        X_sm, y_sm = stratum_smote(X_IN_TR, y_IN_TR, ratio=sr, seed_i=SEED + ti)
        clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=500 + ti, override={"scale_pos_weight": 1.0, "n_estimators": 1200}))
        clf.fit(X_sm, y_sm, eval_set=[(X_IN_VA, y_IN_VA)], verbose=False)
        auc_in = float(roc_auc_score(y_IN_VA, clf.predict_proba(X_IN_VA)[:, 1]))
        HPO_LOG.append({"Engine": "XGBoost", "Study": "StratumSMOTE", "Trial": ti, "Inner_AUC": auc_in, "Params": f"ratio={sr}"})
        if auc_in > best_sa:
            best_sa, best_sr = auc_in, sr

    oof_x5, test_x5 = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        fc = FOLD_DATA[f_id]
        X_sm, y_sm = stratum_smote(fc["X_tr"], fc["y_tr"], ratio=best_sr, seed_i=SEED + 550 + f_id)
        clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=550 + f_id, override={"scale_pos_weight": 1.0}))
        clf.fit(X_sm, y_sm, eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
        pl = fit_platt(logit(clip_p(clf.predict_proba(fc["X_tr"])[:, 1])), fc["y_tr"])
        oof_x5[fc["va_idx"]] = apply_platt(pl, logit(clip_p(clf.predict_proba(fc["X_va"])[:, 1])))
        test_x5 += apply_platt(pl, logit(clip_p(clf.predict_proba(fc["X_te"])[:, 1]))) / 5.0
    register("XGB_5_FullOpt_StratumSMOTE", "XGBoost", f"StratumSMOTE(r={best_sr})", oof_x5, test_x5, time.time() - t0, f"ratio={best_sr}")

    # --- XGB_6: Hybrid Data+Model (Mild Stratum-SMOTE 0.35 + Mild SPW 1.5 + MaxDelta) ---
    t0 = time.time()
    oof_x6, test_x6 = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        fc = FOLD_DATA[f_id]
        X_sm, y_sm = stratum_smote(fc["X_tr"], fc["y_tr"], ratio=0.35, seed_i=SEED + 650 + f_id)
        clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=650 + f_id, override={"scale_pos_weight": 1.5, "max_delta_step": 2.0}))
        clf.fit(X_sm, y_sm, eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
        pl = fit_platt(logit(clip_p(clf.predict_proba(fc["X_tr"])[:, 1])), fc["y_tr"])
        oof_x6[fc["va_idx"]] = apply_platt(pl, logit(clip_p(clf.predict_proba(fc["X_va"])[:, 1])))
        test_x6 += apply_platt(pl, logit(clip_p(clf.predict_proba(fc["X_te"])[:, 1]))) / 5.0
    register("XGB_6_FullOpt_Hybrid_SMOTE_SPW", "XGBoost", "Hybrid_SMOTE0.35+SPW1.5", oof_x6, test_x6, time.time() - t0, "ratio=0.35,spw=1.5")

# --- XGB_7: Natural Prior (spw=1.0) Full-Opt Reference (Tests Elor 2022 Theory!) ---
t0 = time.time()
oof_x7, test_x7 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    clf = xgb.XGBClassifier(**build_xgb_params(best_xgb_p, seed_offset=750 + f_id, override={"scale_pos_weight": 1.0, "max_delta_step": 0.0}))
    clf.fit(fc["X_tr"], fc["y_tr"], eval_set=[(fc["X_va"], fc["y_va"])], verbose=False)
    oof_x7[fc["va_idx"]] = clf.predict_proba(fc["X_va"])[:, 1]
    test_x7 += clf.predict_proba(fc["X_te"])[:, 1] / 5.0
register("XGB_7_FullOpt_Natural_Ref", "XGBoost", "NaturalPrior(spw=1.0)", oof_x7, test_x7, time.time() - t0, "spw=1.0 + best_xgb_p")

gc.collect()

# ==============================================================================
# PART B: FULL THEORETICAL CATBOOST OPTIMIZATION + IMBALANCED THEORY (7 VARIANTS)
# ==============================================================================
print("\n" + "=" * 78, flush=True)
print("[PART B] CatBoost Full-Parameter Optuna TPE (24 Trials) + 7 Imbalanced Variants", flush=True)
print("=" * 78, flush=True)

def cb_base_objective(trial):
    gp = trial.suggest_categorical("grow_policy", ["SymmetricTree", "Depthwise", "Lossguide"])
    bt = trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"])
    spw = trial.suggest_float("scale_pos_weight", 1.0, NEG_POS_RATIO)
    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 1500,
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.075, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 28.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 8.0, log=True),
        "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
        "grow_policy": gp,
        "bootstrap_type": bt,
        "scale_pos_weight": spw,
        "rsm": trial.suggest_float("rsm", 0.50, 1.0),
        "thread_count": N_CPUS,
        "random_seed": SEED + trial.number,
        "verbose": 0,
    }
    if gp == "Lossguide":
        params["max_leaves"] = trial.suggest_int("max_leaves", 16, 64)
        params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 8, 80)
    elif gp == "Depthwise":
        params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 8, 80)

    if bt == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 2.5)
    elif bt in ("Bernoulli", "MVS"):
        params["subsample"] = trial.suggest_float("subsample", 0.58, 0.95)

    clf = CatBoostClassifier(**params)
    clf.fit(X_IN_TR, y_IN_TR, eval_set=(X_IN_VA, y_IN_VA), early_stopping_rounds=70, verbose=False)
    p_va = clf.predict_proba(X_IN_VA)[:, 1]
    auc = float(roc_auc_score(y_IN_VA, p_va))
    HPO_LOG.append({"Engine": "CatBoost", "Study": "FullSpace_AllParams", "Trial": trial.number, "Inner_AUC": auc, "Params": str(trial.params)})
    return auc

t0 = time.time()
study_cb = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED + 100))
study_cb.optimize(cb_base_objective, n_trials=24, show_progress_bar=False)
top3_cb_trials = sorted(study_cb.trials, key=lambda t: t.value if t.value is not None else -1.0, reverse=True)[:3]
print(f"[CB HPO] Best Inner AUC={study_cb.best_value:.5f} in {time.time()-t0:.1f}s | Params={study_cb.best_params}", flush=True)

def build_cb_params(raw_p, seed_offset=0, override=None):
    p = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 2200,
        "thread_count": N_CPUS,
        "random_seed": SEED + seed_offset,
        "verbose": 0,
    }
    p.update(raw_p)
    if override:
        p.update(override)
    # Clean incompatible keys if grow_policy/bootstrap_type overridden
    gp = p.get("grow_policy", "SymmetricTree")
    if gp == "SymmetricTree":
        p.pop("max_leaves", None)
        p.pop("min_data_in_leaf", None)
    elif gp == "Depthwise":
        p.pop("max_leaves", None)
    bt = p.get("bootstrap_type", "Bayesian")
    if bt == "Bayesian":
        p.pop("subsample", None)
    else:
        p.pop("bagging_temperature", None)
    return p

# --- CB_1: Full-Space Optuna Top-3 T+E (Continuous SPW + Analytical Prior Shift) ---
for rank_i, tr_obj in enumerate(top3_cb_trials, start=1):
    t0 = time.time()
    spw_val = float(tr_obj.params["scale_pos_weight"])
    oof_p, test_p = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        fc = FOLD_DATA[f_id]
        clf = CatBoostClassifier(**build_cb_params(tr_obj.params, seed_offset=1000 + f_id * 17 + rank_i))
        clf.fit(fc["X_tr"], fc["y_tr"], eval_set=(fc["X_va"], fc["y_va"]), early_stopping_rounds=90, verbose=False)
        oof_p[fc["va_idx"]] = prior_shift_from_spw(clf.predict_proba(fc["X_va"])[:, 1], spw_val)
        test_p += prior_shift_from_spw(clf.predict_proba(fc["X_te"])[:, 1], spw_val) / 5.0
    register(f"CB_1_FullOpt_SPW_TE{rank_i}", "CatBoost", f"SPW={spw_val:.2f}+{tr_obj.params['grow_policy']}", oof_p, test_p, time.time() - t0, str(tr_obj.params))

best_cb_p = study_cb.best_params

# --- CB_2: SymmetricTree + MVS (Minimum Variance Sampling + Sqrt-Balanced) ---
t0 = time.time()
sqrt_spw = math.sqrt(NEG_POS_RATIO)
oof_c2, test_c2 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    p_c2 = build_cb_params(best_cb_p, seed_offset=1200 + f_id, override={
        "grow_policy": "SymmetricTree", "bootstrap_type": "MVS", "subsample": 0.80, "scale_pos_weight": sqrt_spw
    })
    clf = CatBoostClassifier(**p_c2)
    clf.fit(fc["X_tr"], fc["y_tr"], eval_set=(fc["X_va"], fc["y_va"]), early_stopping_rounds=90, verbose=False)
    oof_c2[fc["va_idx"]] = prior_shift_from_spw(clf.predict_proba(fc["X_va"])[:, 1], sqrt_spw)
    test_c2 += prior_shift_from_spw(clf.predict_proba(fc["X_te"])[:, 1], sqrt_spw) / 5.0
register("CB_2_FullOpt_Sym_MVS_Sqrt", "CatBoost", f"Symmetric+MVS+SqrtSPW({sqrt_spw:.2f})", oof_c2, test_c2, time.time() - t0, "SymmetricTree+MVS+SqrtSPW")

# --- CB_3: Depthwise + Bayesian Bootstrap + Natural Prior ---
t0 = time.time()
oof_c3, test_c3 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    p_c3 = build_cb_params(best_cb_p, seed_offset=1300 + f_id, override={
        "grow_policy": "Depthwise", "min_data_in_leaf": 25, "bootstrap_type": "Bayesian", "bagging_temperature": 0.8, "scale_pos_weight": 1.0
    })
    clf = CatBoostClassifier(**p_c3)
    clf.fit(fc["X_tr"], fc["y_tr"], eval_set=(fc["X_va"], fc["y_va"]), early_stopping_rounds=90, verbose=False)
    oof_c3[fc["va_idx"]] = clf.predict_proba(fc["X_va"])[:, 1]
    test_c3 += clf.predict_proba(fc["X_te"])[:, 1] / 5.0
register("CB_3_FullOpt_Depth_Bayes_Nat", "CatBoost", "Depthwise+Bayesian+Natural", oof_c3, test_c3, time.time() - t0, "Depthwise+Bayesian+spw=1.0")

# --- CB_4: Native C++ CatBoost Focal Loss (Tuned alpha & gamma) ---
t0 = time.time()
cb_fg_grid = [(0.25, 1.0), (0.35, 1.5), (0.45, 2.0), (0.50, 1.5)]
best_cfg, best_cfa = (0.35, 1.5), -1.0
for ti, (a_v, g_v) in enumerate(cb_fg_grid):
    p_cf = build_cb_params(best_cb_p, seed_offset=1400 + ti, override={
        "loss_function": f"Focal:focal_alpha={a_v};focal_gamma={g_v}", "scale_pos_weight": 1.0, "iterations": 1200
    })
    p_cf.pop("scale_pos_weight", None)
    clf = CatBoostClassifier(**p_cf)
    clf.fit(X_IN_TR, y_IN_TR, eval_set=(X_IN_VA, y_IN_VA), early_stopping_rounds=70, verbose=False)
    auc_in = float(roc_auc_score(y_IN_VA, clf.predict(X_IN_VA, prediction_type="RawFormulaVal")))
    HPO_LOG.append({"Engine": "CatBoost", "Study": "NativeFocal", "Trial": ti, "Inner_AUC": auc_in, "Params": f"alpha={a_v},gamma={g_v}"})
    if auc_in > best_cfa:
        best_cfa, best_cfg = auc_in, (a_v, g_v)

oof_c4, test_c4 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    p_cf = build_cb_params(best_cb_p, seed_offset=1450 + f_id, override={
        "loss_function": f"Focal:focal_alpha={best_cfg[0]};focal_gamma={best_cfg[1]}"
    })
    p_cf.pop("scale_pos_weight", None)
    clf = CatBoostClassifier(**p_cf)
    clf.fit(fc["X_tr"], fc["y_tr"], eval_set=(fc["X_va"], fc["y_va"]), early_stopping_rounds=90, verbose=False)
    pl = fit_platt(clf.predict(fc["X_tr"], prediction_type="RawFormulaVal"), fc["y_tr"])
    oof_c4[fc["va_idx"]] = apply_platt(pl, clf.predict(fc["X_va"], prediction_type="RawFormulaVal"))
    test_c4 += apply_platt(pl, clf.predict(fc["X_te"], prediction_type="RawFormulaVal")) / 5.0
register("CB_4_FullOpt_NativeFocal", "CatBoost", f"NativeFocal(a={best_cfg[0]},g={best_cfg[1]})", oof_c4, test_c4, time.time() - t0, f"alpha={best_cfg[0]},gamma={best_cfg[1]}")

# --- CB_5: Full-Space Optuna CatBoost EasyEnsemble 1:1 (M=10 Balanced Bags + Bayes Shift) ---
t0 = time.time()
oof_c5, test_c5 = np.zeros(len(y_all)), np.zeros(len(id_test))
n_bags_c5 = 10
for f_id in range(1, 6):
    fc = FOLD_DATA[f_id]
    va_b, te_b = [], []
    pi_f = float(fc["y_tr"].mean())
    for b in range(n_bags_c5):
        Xb, yb = sample_bal_1to1(fc["X_tr"], fc["y_tr"], SEED + 1500 + f_id * 31 + b)
        p_b = build_cb_params(best_cb_p, seed_offset=1500 + f_id * 31 + b, override={"scale_pos_weight": 1.0})
        clf = CatBoostClassifier(**p_b)
        clf.fit(Xb, yb, eval_set=(fc["X_va"], fc["y_va"]), early_stopping_rounds=80, verbose=False)
        va_b.append(bayes_prior_shift(clf.predict_proba(fc["X_va"])[:, 1], pi_f, 0.5))
        te_b.append(bayes_prior_shift(clf.predict_proba(fc["X_te"])[:, 1], pi_f, 0.5))
    oof_c5[fc["va_idx"]] = np.mean(va_b, axis=0)
    test_c5 += np.mean(te_b, axis=0) / 5.0
register("CB_5_FullOpt_EasyEns_10Bags", "CatBoost", "EasyEnsemble_1to1_M10", oof_c5, test_c5, time.time() - t0, f"M={n_bags_c5} + best_cb_p")

# --- CB_6: Stratum-Locked SMOTE-NC + Full-Space Optuna CatBoost ---
if HAS_IMBLEARN:
    t0 = time.time()
    oof_c6, test_c6 = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        fc = FOLD_DATA[f_id]
        X_sm, y_sm = stratum_smote(fc["X_tr"], fc["y_tr"], ratio=0.45, seed_i=SEED + 1650 + f_id)
        p_s = build_cb_params(best_cb_p, seed_offset=1650 + f_id, override={"scale_pos_weight": 1.0})
        clf = CatBoostClassifier(**p_s)
        clf.fit(X_sm, y_sm, eval_set=(fc["X_va"], fc["y_va"]), early_stopping_rounds=90, verbose=False)
        pl = fit_platt(logit(clip_p(clf.predict_proba(fc["X_tr"])[:, 1])), fc["y_tr"])
        oof_c6[fc["va_idx"]] = apply_platt(pl, logit(clip_p(clf.predict_proba(fc["X_va"])[:, 1])))
        test_c6 += apply_platt(pl, logit(clip_p(clf.predict_proba(fc["X_te"])[:, 1]))) / 5.0
    register("CB_6_FullOpt_StratumSMOTE", "CatBoost", "StratumSMOTE(r=0.45)", oof_c6, test_c6, time.time() - t0, "ratio=0.45 + best_cb_p")

# ==============================================================================
# PART C: STRICTLY NESTED LOGIT BLEND (XGB-Only, CB-Only, & Grand XGB+CB Fusion)
# ==============================================================================
def nested_logit_blend(model_names, blend_name, engine_tag):
    t0 = time.time()
    Z_oof = np.column_stack([logit(OOF_DICT[m]) for m in model_names])
    Z_te = np.column_stack([logit(TEST_DICT[m]) for m in model_names])
    oof_b, test_b = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        tr_m, va_m = (folds != f_id), (folds == f_id)
        lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500)
        lr.fit(Z_oof[tr_m], y_all[tr_m])
        oof_b[va_m] = lr.predict_proba(Z_oof[va_m])[:, 1]
        test_b += lr.predict_proba(Z_te)[:, 1] / 5.0
    register(blend_name, engine_tag, f"NestedLogitBlend({len(model_names)})", oof_b, test_b, time.time() - t0, ",".join(model_names))

xgb_models = [k for k in OOF_DICT if k.startswith("XGB_")]
cb_models = [k for k in OOF_DICT if k.startswith("CB_")]
nested_logit_blend(xgb_models, "ENS_EXP021_XGB_Only_Blend", "XGBoost_Blend")
nested_logit_blend(cb_models, "ENS_EXP021_CB_Only_Blend", "CatBoost_Blend")
nested_logit_blend(xgb_models + cb_models, "ENS_EXP021_XGB_CB_Grand", "XGB+CB_Grand")

# ==============================================================================
# SAVE 100% APACHE PARQUET ARTIFACTS (ZERO CSV!)
# ==============================================================================
OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else "modeling_script/output"
os.makedirs(OUT_DIR, exist_ok=True)

oof_df = pd.DataFrame({"ID": id_train, "Fold": folds, "Y": y_all})
test_df = pd.DataFrame({"ID": id_test})
for k in OOF_DICT:
    oof_df[k] = OOF_DICT[k].astype(np.float32)
    test_df[k] = TEST_DICT[k].astype(np.float32)

sum_df = pd.DataFrame(SUMMARY_ROWS).sort_values("OOF_AUC", ascending=False).reset_index(drop=True)
hpo_df = pd.DataFrame(HPO_LOG)

oof_df.to_parquet(os.path.join(OUT_DIR, "oof_exp_021_xgb_cb_fullopt.parquet"), index=False)
test_df.to_parquet(os.path.join(OUT_DIR, "test_exp_021_xgb_cb_fullopt.parquet"), index=False)
sum_df.to_parquet(os.path.join(OUT_DIR, "exp_021_summary.parquet"), index=False)
hpo_df.to_parquet(os.path.join(OUT_DIR, "exp_021_hpo_trials.parquet"), index=False)

print("\n" + "=" * 78, flush=True)
print(f"[EXP_021 COMPLETE] Runtime={(time.time()-T0_GLOBAL)/60:.2f} min | Models={len(OOF_DICT)} | HPO Trials={len(hpo_df)}", flush=True)
print("=" * 78, flush=True)
print(sum_df[["Model", "Engine", "OOF_AUC", "Brier", "ECE", "BA_Nested", "BA_Vertex1334", "OOF_Test_KS"]].to_string(index=False), flush=True)
