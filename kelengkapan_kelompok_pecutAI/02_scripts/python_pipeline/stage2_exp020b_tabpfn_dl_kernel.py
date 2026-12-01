#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_020B (Stage 2: TabPFN v2, TabM, RealMLP, ResTabMLP-Focal,
#           Multi-Gamma Nystroem SVM/SVR, SMOTE-NC SVM, Exact BalBag RBF-SVC/SVR,
#           Tuned Non-Parametric & Calibrated Parametric Suite)
# ==============================================================================
# STRICTLY NON-SUBMISSION (Kaggle Cloud GPU Private Kernel)
# 100% Apache Parquet Output (ZERO CSV files written)
# Bit-Exact 5-Fold Stratified CV (SHA-256 prefix: feb32c5146ef34de)
# ZERO One-Shot Models: Every model tuned via inner validation & logged.
# ==============================================================================

import base64
import gc
import hashlib
import math
import os
import subprocess
import sys
import time
import warnings
import zlib

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 0. Dependency Bootstrap (Fast 2.5s Internet Probe — Zero Timeout Waste!)
# ------------------------------------------------------------------------------
import socket

def check_online(timeout_sec=2.5):
    try:
        with socket.create_connection(("pypi.org", 443), timeout=timeout_sec):
            return True
    except Exception:
        return False

HAS_INTERNET = check_online()
print(f"[NET] Internet active: {HAS_INTERNET}", flush=True)

def ensure_pkg(import_name, pip_spec=None):
    try:
        __import__(import_name)
        return True
    except Exception:
        if not HAS_INTERNET:
            print(f"[BOOTSTRAP] Offline container — skipping pip install for {import_name}", flush=True)
            return False
        spec = pip_spec or import_name
        print(f"[BOOTSTRAP] Installing {spec} ...", flush=True)
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", spec],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            __import__(import_name)
            print(f"[BOOTSTRAP] OK: {import_name}", flush=True)
            return True
        except Exception as e:
            print(f"[BOOTSTRAP] WARN: Could not install {spec}: {e}", flush=True)
            return False

HAS_IMBLEARN = ensure_pkg("imblearn", "imbalanced-learn")
HAS_TABPFN = ensure_pkg("tabpfn", "tabpfn>=2.0.0,<2.2.0")
HAS_PYTABKIT = ensure_pkg("pytabkit", "pytabkit")

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 1581
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_GPU = torch.cuda.is_available()
DL_EPOCHS_HPO = 22 if IS_GPU else 12
DL_EPOCHS_FULL = 34 if IS_GPU else 20
DL_BATCH = 512 if IS_GPU else 1024
TABM_K = 16 if IS_GPU else 8
if not IS_GPU:
    torch.set_num_threads(max(1, os.cpu_count() or 4))
T0_GLOBAL = time.time()
print(f"[INIT] Device={DEVICE} | CPUs={os.cpu_count()} | PyTorch={torch.__version__} | TabPFN={HAS_TABPFN} | PyTabKit={HAS_PYTABKIT} | ImbLearn={HAS_IMBLEARN}", flush=True)
if torch.cuda.is_available():
    print(f"[INIT] GPU={torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB", flush=True)

# ------------------------------------------------------------------------------
# 1. Load Data & Bit-Exact CV Folds
# ------------------------------------------------------------------------------
EMBEDDED_FOLDS_B64 = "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"
EXPECTED_FOLD_HASH = "feb32c5146ef34de"

def load_kaggle_data():
    candidates_tr = [
        "/kaggle/input/data-science-competition-2026/training_data.csv",
        "/kaggle/input/competitions/data-science-competition-2026/training_data.csv",
        "/kaggle/input/data-science-competition-2026/train.csv",
        "data/train.parquet",
    ]
    candidates_te = [
        "/kaggle/input/data-science-competition-2026/testing_data.csv",
        "/kaggle/input/competitions/data-science-competition-2026/testing_data.csv",
        "/kaggle/input/data-science-competition-2026/test.csv",
        "data/test.parquet",
    ]
    tr_path = next((p for p in candidates_tr if os.path.exists(p)), None)
    te_path = next((p for p in candidates_te if os.path.exists(p)), None)
    if tr_path is None or te_path is None:
        for root, _, files in os.walk("/kaggle/input"):
            for f in files:
                fl = f.lower()
                if ("training_data" in fl or fl in ("train.csv", "train.parquet")) and tr_path is None:
                    tr_path = os.path.join(root, f)
                if ("testing_data" in fl or fl in ("test.csv", "test.parquet")) and te_path is None:
                    te_path = os.path.join(root, f)
    assert tr_path and te_path, f"Could not find train/test data! tr={tr_path}, te={te_path}"
    train = pd.read_parquet(tr_path) if tr_path.endswith(".parquet") else pd.read_csv(tr_path)
    test = pd.read_parquet(te_path) if te_path.endswith(".parquet") else pd.read_csv(te_path)
    train = train.sort_values("ID").reset_index(drop=True)
    test = test.sort_values("ID").reset_index(drop=True)

    # Decode bit-exact folds
    raw_str = zlib.decompress(base64.b64decode(EMBEDDED_FOLDS_B64)).decode("ascii")
    got_hash = hashlib.sha256(raw_str.encode("ascii")).hexdigest()[:16]
    assert got_hash == EXPECTED_FOLD_HASH, f"Fold hash mismatch: {got_hash} != {EXPECTED_FOLD_HASH}"
    folds = np.array([int(ch) for ch in raw_str], dtype=np.int32)
    assert len(folds) == len(train), f"Folds len {len(folds)} != train len {len(train)}"
    print(f"[DATA] Train={train.shape} | Test={test.shape} | FoldHash={got_hash} | Prior={train['Y'].mean():.5f}", flush=True)
    return train, test, folds

train_raw, test_raw, folds = load_kaggle_data()
y_all = train_raw["Y"].values.astype(np.int32)
id_train = train_raw["ID"].values
id_test = test_raw["ID"].values
PI_PRIOR = float(y_all.mean())

# ------------------------------------------------------------------------------
# 2. FE v6 Pipeline (Identical to Stage 1: F0-F5 Static + Strictly In-Fold F6 & F7)
# ------------------------------------------------------------------------------
def build_fe_v6_static(df_in):
    df = df_in.drop(columns=[c for c in ["ID", "Y"] if c in df_in.columns]).copy()
    raw_cols = [f"X{i}" for i in range(1, 12)]
    for c in raw_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)

    eps = 1e-6
    x1, x2, x3, x4, x5 = df["X1"], df["X2"], df["X3"], df["X4"], df["X5"]
    x6, x7, x8, x9, x10, x11 = df["X6"], df["X7"], df["X8"], df["X9"], df["X10"], df["X11"]

    # F1: Zero-inflation & Regime indicators
    df["is_x8_zero"] = (x8 <= 0).astype(np.float32)
    df["is_x9_zero"] = (x9 <= 0).astype(np.float32)
    df["is_x8_x9_both_zero"] = ((x8 <= 0) & (x9 <= 0)).astype(np.float32)
    df["is_x8_pos_x9_zero"] = ((x8 > 0) & (x9 <= 0)).astype(np.float32)
    df["is_x1_zero"] = (x1 <= 0).astype(np.float32)
    df["is_x6_zero"] = (x6 <= 0).astype(np.float32)
    df["is_x7_zero"] = (x7 <= 0).astype(np.float32)
    df["is_x10_zero"] = (x10 <= 0).astype(np.float32)
    df["zero_count_raw"] = (df[raw_cols] <= 0).sum(axis=1).astype(np.float32)

    # F2: Log1p transforms for skewed continuous features
    for c in ["X1", "X2", "X3", "X6", "X7", "X8", "X9", "X10", "X11"]:
        df[f"log1p_{c}"] = np.log1p(np.clip(df[c].values, 0.0, None)).astype(np.float32)

    # F3: Domain & Behavioral Ratios (Telecom Banking Top-Up)
    df["ratio_x8_x9"] = (x8 / (x9 + 1.0)).astype(np.float32)
    df["ratio_x9_x8"] = (x9 / (x8 + 1.0)).astype(np.float32)
    df["diff_x8_x9"] = (x8 - x9).astype(np.float32)
    df["sum_x8_x9"] = (x8 + x9).astype(np.float32)
    df["prod_log_x8_x9"] = (df["log1p_X8"] * df["log1p_X9"]).astype(np.float32)

    df["ratio_x6_x7"] = (x6 / (x7 + 1.0)).astype(np.float32)
    df["sum_x6_x7"] = (x6 + x7).astype(np.float32)
    df["diff_x6_x7"] = (x6 - x7).astype(np.float32)

    df["ratio_x1_x2"] = (x1 / (x2 + 1.0)).astype(np.float32)
    df["ratio_x2_x3"] = (x2 / (x3 + 1.0)).astype(np.float32)
    df["ratio_x1_x3"] = (x1 / (x3 + 1.0)).astype(np.float32)
    df["ratio_x10_x11"] = (x10 / (x11 + 1.0)).astype(np.float32)
    df["ratio_x8_x1"] = (x8 / (x1 + 1.0)).astype(np.float32)
    df["ratio_x8_x10"] = (x8 / (x10 + 1.0)).astype(np.float32)
    df["ratio_x9_x10"] = (x9 / (x10 + 1.0)).astype(np.float32)
    df["ratio_x6_x1"] = (x6 / (x1 + 1.0)).astype(np.float32)
    df["ratio_x7_x1"] = (x7 / (x1 + 1.0)).astype(np.float32)

    # F4: Discrete / Categorical Interaction Codes (X4, X5, X8==0)
    x4_int = np.round(x4.values).astype(np.int32)
    x5_int = np.round(x5.values).astype(np.int32)
    z8_int = (x8.values <= 0).astype(np.int32)
    z9_int = (x9.values <= 0).astype(np.int32)
    df["cat_x4_x5"] = (x4_int * 100 + x5_int).astype(np.float32)
    df["cat_x4_z8"] = (x4_int * 10 + z8_int).astype(np.float32)
    df["cat_x5_z8"] = (x5_int * 10 + z8_int).astype(np.float32)
    df["cat_x4_x5_z8"] = (x4_int * 1000 + x5_int * 10 + z8_int).astype(np.float32)
    df["cat_z8_z9"] = (z8_int * 2 + z9_int).astype(np.float32)

    # F5: Non-linear Polynomial & Interaction Terms on Top Signal Features
    df["log_x8_sq"] = (df["log1p_X8"] ** 2).astype(np.float32)
    df["log_x9_sq"] = (df["log1p_X9"] ** 2).astype(np.float32)
    df["log_x1_x8"] = (df["log1p_X1"] * df["log1p_X8"]).astype(np.float32)
    df["log_x2_x8"] = (df["log1p_X2"] * df["log1p_X8"]).astype(np.float32)
    df["log_x10_x8"] = (df["log1p_X10"] * df["log1p_X8"]).astype(np.float32)
    df["log_x11_x8"] = (df["log1p_X11"] * df["log1p_X8"]).astype(np.float32)
    df["log_x6_x8"] = (df["log1p_X6"] * df["log1p_X8"]).astype(np.float32)
    df["log_x7_x9"] = (df["log1p_X7"] * df["log1p_X9"]).astype(np.float32)
    df["x4_x_logx8"] = (x4 * df["log1p_X8"]).astype(np.float32)
    df["x5_x_logx8"] = (x5 * df["log1p_X8"]).astype(np.float32)

    # Clean inf/nan
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return df

X_tr_static = build_fe_v6_static(train_raw)
X_te_static = build_fe_v6_static(test_raw)
STATIC_COLS = list(X_tr_static.columns)
print(f"[FE_STATIC] Built {len(STATIC_COLS)} static F0-F5 features.", flush=True)

# Strictly In-Fold F6 (Empirical Bayes Target Encoding) + F7 (Prototype & KNN Density)
TE_CAT_COLS = ["X4", "X5", "cat_x4_x5", "cat_x4_z8", "cat_x5_z8", "cat_x4_x5_z8"]
KNN_BASE_COLS = [
    "log1p_X1", "log1p_X2", "log1p_X3", "X4", "X5",
    "log1p_X6", "log1p_X7", "log1p_X8", "log1p_X9", "log1p_X10", "log1p_X11",
    "is_x8_zero", "is_x9_zero", "ratio_x8_x9", "ratio_x6_x7",
]

def add_in_fold_f6_f7(X_tr_df, y_tr, X_va_df, X_te_df, m_smooth=50.0):
    prior = float(np.mean(y_tr))
    f6_tr, f6_va, f6_te = {}, {}, {}

    # F6: Empirical Bayes TE with inner-5-fold OOF on X_tr_df to avoid self-leakage
    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    # Use deterministic 5-way modulo stratified split on tr for OOF TE
    idx_pos = np.where(y_tr == 1)[0]
    idx_neg = np.where(y_tr == 0)[0]
    in_fold = np.zeros(len(y_tr), dtype=np.int32)
    in_fold[idx_pos] = np.arange(len(idx_pos)) % 5
    in_fold[idx_neg] = np.arange(len(idx_neg)) % 5

    for col in TE_CAT_COLS:
        tr_vals = X_tr_df[col].values
        va_vals = X_va_df[col].values
        te_vals = X_te_df[col].values

        # Full-tr mapping for va & te
        tmp = pd.DataFrame({"k": tr_vals, "y": y_tr})
        stats = tmp.groupby("k")["y"].agg(["count", "mean"])
        te_map = (stats["count"] * stats["mean"] + m_smooth * prior) / (stats["count"] + m_smooth)
        f6_va[f"ebte_{col}"] = pd.Series(va_vals).map(te_map).fillna(prior).values.astype(np.float32)
        f6_te[f"ebte_{col}"] = pd.Series(te_vals).map(te_map).fillna(prior).values.astype(np.float32)

        # Out-of-inner-fold mapping for tr
        oof_te = np.full(len(y_tr), prior, dtype=np.float32)
        for k_in in range(5):
            m_fit = in_fold != k_in
            m_val = in_fold == k_in
            tmp_in = pd.DataFrame({"k": tr_vals[m_fit], "y": y_tr[m_fit]})
            st_in = tmp_in.groupby("k")["y"].agg(["count", "mean"])
            mp_in = (st_in["count"] * st_in["mean"] + m_smooth * prior) / (st_in["count"] + m_smooth)
            oof_te[m_val] = pd.Series(tr_vals[m_val]).map(mp_in).fillna(prior).values.astype(np.float32)
        f6_tr[f"ebte_{col}"] = oof_te

    # F7: Class Centroid Distances + Brute-Force KNN Local Density (15D OpenBLAS GEMM -> <0.8s/fold!)
    sc = StandardScaler()
    Z_tr = sc.fit_transform(X_tr_df[KNN_BASE_COLS].values).astype(np.float32)
    Z_va = sc.transform(X_va_df[KNN_BASE_COLS].values).astype(np.float32)
    Z_te = sc.transform(X_te_df[KNN_BASE_COLS].values).astype(np.float32)

    c0 = Z_tr[y_tr == 0].mean(axis=0, keepdims=True)
    c1 = Z_tr[y_tr == 1].mean(axis=0, keepdims=True)
    for name, Z, out_d in [("tr", Z_tr, f6_tr), ("va", Z_va, f6_va), ("te", Z_te, f6_te)]:
        d0 = np.linalg.norm(Z - c0, axis=1).astype(np.float32)
        d1 = np.linalg.norm(Z - c1, axis=1).astype(np.float32)
        out_d["dist_c0"] = d0
        out_d["dist_c1"] = d1
        out_d["dist_ratio_c1_c0"] = (d1 / (d0 + 1e-5)).astype(np.float32)

    # Brute-force KNN mean distance & minority ratio (k=30)
    nn_all = NearestNeighbors(n_neighbors=31, algorithm="brute", metric="euclidean", n_jobs=-1)
    nn_all.fit(Z_tr)
    d_tr, idx_tr = nn_all.kneighbors(Z_tr)
    # Exclude self (index 0) for tr
    f6_tr["knn30_mean_dist"] = d_tr[:, 1:].mean(axis=1).astype(np.float32)
    f6_tr["knn30_pos_rate"] = y_tr[idx_tr[:, 1:]].mean(axis=1).astype(np.float32)

    d_va, idx_va = nn_all.kneighbors(Z_va, n_neighbors=30)
    f6_va["knn30_mean_dist"] = d_va.mean(axis=1).astype(np.float32)
    f6_va["knn30_pos_rate"] = y_tr[idx_va].mean(axis=1).astype(np.float32)

    d_te, idx_te = nn_all.kneighbors(Z_te, n_neighbors=30)
    f6_te["knn30_mean_dist"] = d_te.mean(axis=1).astype(np.float32)
    f6_te["knn30_pos_rate"] = y_tr[idx_te].mean(axis=1).astype(np.float32)

    df_tr_out = pd.concat([X_tr_df.reset_index(drop=True), pd.DataFrame(f6_tr)], axis=1)
    df_va_out = pd.concat([X_va_df.reset_index(drop=True), pd.DataFrame(f6_va)], axis=1)
    df_te_out = pd.concat([X_te_df.reset_index(drop=True), pd.DataFrame(f6_te)], axis=1)
    return df_tr_out, df_va_out, df_te_out

# Precompute per-fold FE v6 + RankGauss matrices ONCE to save time across 17 models!
print("[PREP] Precomputing 5-fold FE v6 (F0-F7) + In-Fold RankGauss matrices...", flush=True)
FOLD_CACHE = {}
for f_id in range(1, 6):
    t_f = time.time()
    tr_idx = np.where(folds != f_id)[0]
    va_idx = np.where(folds == f_id)[0]
    X_tr_f, X_va_f, X_te_f = add_in_fold_f6_f7(
        X_tr_static.iloc[tr_idx], y_all[tr_idx], X_tr_static.iloc[va_idx], X_te_static
    )
    qt = QuantileTransformer(
        n_quantiles=1000, output_distribution="normal", subsample=36000, random_state=SEED + f_id
    )
    X_tr_rg = np.clip(qt.fit_transform(X_tr_f.values), -5.0, 5.0).astype(np.float32)
    X_va_rg = np.clip(qt.transform(X_va_f.values), -5.0, 5.0).astype(np.float32)
    X_te_rg = np.clip(qt.transform(X_te_f.values), -5.0, 5.0).astype(np.float32)

    FOLD_CACHE[f_id] = {
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "y_tr": y_all[tr_idx],
        "y_va": y_all[va_idx],
        "X_tr_raw": X_tr_f.values.astype(np.float32),
        "X_va_raw": X_va_f.values.astype(np.float32),
        "X_te_raw": X_te_f.values.astype(np.float32),
        "X_tr_rg": X_tr_rg,
        "X_va_rg": X_va_rg,
        "X_te_rg": X_te_rg,
        "X_tr_static": X_tr_static.iloc[tr_idx].values.astype(np.float32),
        "X_va_static": X_tr_static.iloc[va_idx].values.astype(np.float32),
        "X_te_static": X_te_static.values.astype(np.float32),
        "feat_names": list(X_tr_f.columns),
    }
    print(f"  Fold {f_id}: {X_tr_rg.shape[1]} features ready in {time.time()-t_f:.1f}s", flush=True)

FEAT_NAMES = FOLD_CACHE[1]["feat_names"]
N_FEATS = len(FEAT_NAMES)

# ------------------------------------------------------------------------------
# 3. Calibration, Evaluation & Registry Helpers
# ------------------------------------------------------------------------------
def clip_prob(p):
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)

def bayes_prior_shift(p_bal, pi_target=PI_PRIOR, pi_train=0.5):
    p_c = clip_prob(p_bal)
    shift = np.log((pi_target / (1.0 - pi_target)) / (pi_train / (1.0 - pi_train)))
    return expit(logit(p_c) + shift)

def fit_platt(scores_tr, y_tr):
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    lr.fit(np.asarray(scores_tr, dtype=np.float64).reshape(-1, 1), y_tr)
    return lr

def apply_platt(lr, scores):
    return lr.predict_proba(np.asarray(scores, dtype=np.float64).reshape(-1, 1))[:, 1]

def best_ba_threshold(y_true, probs):
    qs = np.linspace(0.05, 0.55, 101)
    best_t, best_ba = PI_PRIOR, 0.0
    for t in qs:
        ba = balanced_accuracy_score(y_true, (probs >= t).astype(np.int32))
        if ba > best_ba:
            best_ba, best_t = ba, t
    return best_t, best_ba

def nested_ba_oof(y_true, oof_p, folds_arr):
    preds = np.zeros_like(y_true)
    for f_id in range(1, 6):
        t_opt, _ = best_ba_threshold(y_true[folds_arr != f_id], oof_p[folds_arr != f_id])
        preds[folds_arr == f_id] = (oof_p[folds_arr == f_id] >= t_opt).astype(np.int32)
    return float(balanced_accuracy_score(y_true, preds))

OOF_STORE = {}
TEST_STORE = {}
SUMMARY_ROWS = []
HPO_ROWS = []

def register_model(name, family, oof_p, test_p, train_sec, best_params_str, status="OK"):
    oof_c = clip_prob(oof_p)
    test_c = clip_prob(test_p)
    OOF_STORE[name] = oof_c
    TEST_STORE[name] = test_c

    fold_aucs = [roc_auc_score(y_all[folds == f], oof_c[folds == f]) for f in range(1, 6)]
    auc_all = float(roc_auc_score(y_all, oof_c))
    auc_sd = float(np.std(fold_aucs, ddof=1))
    pr_auc = float(average_precision_score(y_all, oof_c))
    brier = float(brier_score_loss(y_all, oof_c))
    ll = float(log_loss(y_all, oof_c))
    ba_nested = nested_ba_oof(y_all, oof_c, folds)
    ba_prior = float(balanced_accuracy_score(y_all, (oof_c >= PI_PRIOR).astype(np.int32)))
    ks_stat = float(ks_2samp(oof_c, test_c).statistic)
    mean_p = float(oof_c.mean())

    SUMMARY_ROWS.append({
        "Model": name,
        "Family": family,
        "OOF_AUC": auc_all,
        "Fold_AUC_SD": auc_sd,
        "PR_AUC": pr_auc,
        "Brier": brier,
        "LogLoss": ll,
        "BA_Nested": ba_nested,
        "BA_Prior": ba_prior,
        "Mean_Prob": mean_p,
        "OOF_Test_KS": ks_stat,
        "Train_Sec": float(train_sec),
        "Status": status,
        "Best_Params": best_params_str,
    })
    print(
        f"[DONE] {name:<28s} | AUC={auc_all:.5f} +-{auc_sd:.5f} | Brier={brier:.5f} | "
        f"BA_Nest={ba_nested:.5f} | MeanP={mean_p:.4f} | KS={ks_stat:.4f} | {train_sec:.1f}s",
        flush=True,
    )

def make_inner_split(y_tr, test_size=0.20, seed=SEED):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_i, va_i = next(sss.split(np.zeros(len(y_tr)), y_tr))
    return tr_i, va_i

# ==============================================================================
# BLOCK T: TABPFN v2 TUNED SUITE (GPU, ZERO ONE-SHOT, GRACEFUL GUARD)
# ==============================================================================
print("\n" + "=" * 72, flush=True)
print("[BLOCK T] TabPFN v2 Tuned Suite (Stratified Bagged + EasyEnsemble 1:1 + Clean F0-F5)", flush=True)
print("=" * 72, flush=True)

def run_tabpfn_suite():
    if not HAS_TABPFN:
        print("[BLOCK T] SKIP: tabpfn package unavailable.", flush=True)
        return
    try:
        from tabpfn import TabPFNClassifier
    except Exception as e:
        print(f"[BLOCK T] SKIP: Could not import TabPFNClassifier: {e}", flush=True)
        return

    # Smoke test on tiny subset to verify weights download & GPU compatibility
    try:
        fc1 = FOLD_CACHE[1]
        smoke_clf = TabPFNClassifier(device=str(DEVICE), n_estimators=2)
        smoke_clf.fit(fc1["X_tr_raw"][:256], fc1["y_tr"][:256])
        _ = smoke_clf.predict_proba(fc1["X_va_raw"][:32])[:, 1]
        del smoke_clf
        torch.cuda.empty_cache()
        print("[BLOCK T] TabPFN v2 smoke test PASSED on", DEVICE, flush=True)
    except Exception as e:
        print(f"[BLOCK T] TabPFN v2 smoke test FAILED (likely HF auth/download/VRAM): {e}", flush=True)
        HPO_ROWS.append({"Model": "T_TabPFN_Suite", "Trial": 0, "Params": "smoke_test", "Inner_AUC": 0.0, "Note": str(e)[:200]})
        return

    # --- T1: TabPFN Stratified Bagged Tuned ---
    t0 = time.time()
    fc1 = FOLD_CACHE[1]
    in_tr, in_va = make_inner_split(fc1["y_tr"], test_size=0.20, seed=SEED + 101)
    rng = np.random.RandomState(SEED)

    def sample_strat(X, y, n_max, seed_i):
        if len(y) <= n_max:
            return X, y
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_max, random_state=seed_i)
        idx, _ = next(sss.split(np.zeros(len(y)), y))
        return X[idx], y[idx]

    # Inner HPO on Fold 1 inner split (6,000 rows, fast)
    t1_grid = [
        {"softmax_temperature": 0.75, "n_estimators": 4, "balance_probabilities": False},
        {"softmax_temperature": 0.90, "n_estimators": 4, "balance_probabilities": False},
        {"softmax_temperature": 1.00, "n_estimators": 4, "balance_probabilities": False},
        {"softmax_temperature": 0.90, "n_estimators": 8, "balance_probabilities": False},
    ]
    best_t1_cfg, best_t1_auc = t1_grid[0], -1.0
    Xs_in, ys_in = sample_strat(fc1["X_tr_raw"][in_tr], fc1["y_tr"][in_tr], 6000, SEED + 1)
    for ti, cfg in enumerate(t1_grid):
        try:
            clf = TabPFNClassifier(device=str(DEVICE), **cfg)
            clf.fit(Xs_in, ys_in)
            p_in = clf.predict_proba(fc1["X_tr_raw"][in_va])[:, 1]
            auc_in = float(roc_auc_score(fc1["y_tr"][in_va], p_in))
            HPO_ROWS.append({"Model": "T1_TabPFN_StratBag_Tuned", "Trial": ti, "Params": str(cfg), "Inner_AUC": auc_in, "Note": "OK"})
            if auc_in > best_t1_auc:
                best_t1_auc, best_t1_cfg = auc_in, cfg
            del clf
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [T1 HPO {ti}] error: {e}", flush=True)

    # Full 5-fold Stratified Bagging (M=4 bags x 8,000 rows per fold)
    oof_t1 = np.zeros(len(y_all), dtype=np.float64)
    test_t1 = np.zeros(len(id_test), dtype=np.float64)
    n_bags_t1 = 4
    for f_id in range(1, 6):
        fc = FOLD_CACHE[f_id]
        va_preds, te_preds = [], []
        for b in range(n_bags_t1):
            Xb, yb = sample_strat(fc["X_tr_raw"], fc["y_tr"], 8000, SEED + f_id * 31 + b)
            clf = TabPFNClassifier(device=str(DEVICE), **best_t1_cfg)
            clf.fit(Xb, yb)
            va_preds.append(clf.predict_proba(fc["X_va_raw"])[:, 1])
            te_preds.append(clf.predict_proba(fc["X_te_raw"])[:, 1])
            del clf
            torch.cuda.empty_cache()
        oof_t1[fc["va_idx"]] = np.mean(va_preds, axis=0)
        test_t1 += np.mean(te_preds, axis=0) / 5.0
    register_model("T1_TabPFN_StratBag_Tuned", "TabPFN", oof_t1, test_t1, time.time() - t0, f"{best_t1_cfg} bags={n_bags_t1}")

    # --- T2: TabPFN EasyEnsemble 1:1 Balanced Bagging + In-Fold Bayes Prior Shift ---
    t0 = time.time()
    def sample_balanced_1to1(X, y, n_per_class, seed_i):
        r = np.random.RandomState(seed_i)
        pos_i = np.where(y == 1)[0]
        neg_i = np.where(y == 0)[0]
        p_sel = r.choice(pos_i, size=min(n_per_class, len(pos_i)), replace=False)
        n_sel = r.choice(neg_i, size=min(n_per_class, len(neg_i)), replace=False)
        idx = np.concatenate([p_sel, n_sel])
        r.shuffle(idx)
        return X[idx], y[idx]

    t2_grid = [
        {"softmax_temperature": 0.80, "n_estimators": 4},
        {"softmax_temperature": 0.95, "n_estimators": 4},
        {"softmax_temperature": 1.10, "n_estimators": 4},
    ]
    best_t2_cfg, best_t2_auc = t2_grid[0], -1.0
    Xb_in, yb_in = sample_balanced_1to1(fc1["X_tr_raw"][in_tr], fc1["y_tr"][in_tr], 3500, SEED + 2)
    for ti, cfg in enumerate(t2_grid):
        clf = TabPFNClassifier(device=str(DEVICE), **cfg)
        clf.fit(Xb_in, yb_in)
        p_in = bayes_prior_shift(clf.predict_proba(fc1["X_tr_raw"][in_va])[:, 1], PI_PRIOR, 0.5)
        auc_in = float(roc_auc_score(fc1["y_tr"][in_va], p_in))
        HPO_ROWS.append({"Model": "T2_TabPFN_EasyEns_Tuned", "Trial": ti, "Params": str(cfg), "Inner_AUC": auc_in, "Note": "OK"})
        if auc_in > best_t2_auc:
            best_t2_auc, best_t2_cfg = auc_in, cfg
        del clf
        torch.cuda.empty_cache()

    oof_t2 = np.zeros(len(y_all), dtype=np.float64)
    test_t2 = np.zeros(len(id_test), dtype=np.float64)
    n_bags_t2 = 5
    for f_id in range(1, 6):
        fc = FOLD_CACHE[f_id]
        va_preds, te_preds = [], []
        for b in range(n_bags_t2):
            Xb, yb = sample_balanced_1to1(fc["X_tr_raw"], fc["y_tr"], 4000, SEED + 500 + f_id * 31 + b)
            clf = TabPFNClassifier(device=str(DEVICE), **best_t2_cfg)
            clf.fit(Xb, yb)
            va_preds.append(bayes_prior_shift(clf.predict_proba(fc["X_va_raw"])[:, 1], float(fc["y_tr"].mean()), 0.5))
            te_preds.append(bayes_prior_shift(clf.predict_proba(fc["X_te_raw"])[:, 1], float(fc["y_tr"].mean()), 0.5))
            del clf
            torch.cuda.empty_cache()
        oof_t2[fc["va_idx"]] = np.mean(va_preds, axis=0)
        test_t2 += np.mean(te_preds, axis=0) / 5.0
    register_model("T2_TabPFN_EasyEns_Tuned", "TabPFN", oof_t2, test_t2, time.time() - t0, f"{best_t2_cfg} bags={n_bags_t2}")

    # --- T3: TabPFN Clean F0-F5 (Lower-Dim Static Features, 10k Stratified Bags) ---
    t0 = time.time()
    oof_t3 = np.zeros(len(y_all), dtype=np.float64)
    test_t3 = np.zeros(len(id_test), dtype=np.float64)
    n_bags_t3 = 3
    for f_id in range(1, 6):
        fc = FOLD_CACHE[f_id]
        va_preds, te_preds = [], []
        for b in range(n_bags_t3):
            Xb, yb = sample_strat(fc["X_tr_static"], fc["y_tr"], 9500, SEED + 900 + f_id * 31 + b)
            clf = TabPFNClassifier(device=str(DEVICE), **best_t1_cfg)
            clf.fit(Xb, yb)
            va_preds.append(clf.predict_proba(fc["X_va_static"])[:, 1])
            te_preds.append(clf.predict_proba(fc["X_te_static"])[:, 1])
            del clf
            torch.cuda.empty_cache()
        oof_t3[fc["va_idx"]] = np.mean(va_preds, axis=0)
        test_t3 += np.mean(te_preds, axis=0) / 5.0
    register_model("T3_TabPFN_CleanF0F5_Tuned", "TabPFN", oof_t3, test_t3, time.time() - t0, f"{best_t1_cfg} static_F0F5 bags={n_bags_t3}")

run_tabpfn_suite()
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ==============================================================================
# BLOCK D: SOTA TABULAR DEEP LEARNING (TabM ICLR'25, RealMLP NeurIPS'24, ResTabMLP-Focal)
# ==============================================================================
print("\n" + "=" * 72, flush=True)
print("[BLOCK D] SOTA Tabular Deep Learning on GPU (TabM, RealMLP, ResTabMLP-Focal)", flush=True)
print("=" * 72, flush=True)

# --- D1: Faithful PyTorch GPU TabM (PLE Numeric Embeddings + Rank-1 BatchEnsemble k=16) ---
class PLEEncoder(nn.Module):
    def __init__(self, bin_edges):
        # bin_edges: tensor [n_features, n_bins + 1]
        super().__init__()
        self.register_buffer("left", bin_edges[:, :-1].contiguous())
        self.register_buffer("width", torch.clamp(bin_edges[:, 1:] - bin_edges[:, :-1], min=1e-5).contiguous())
        self.n_features = bin_edges.shape[0]
        self.n_bins = bin_edges.shape[1] - 1

    def forward(self, x):
        # x: [B, F] -> [B, F, n_bins]
        enc = (x.unsqueeze(-1) - self.left.unsqueeze(0)) / self.width.unsqueeze(0)
        enc = torch.clamp(enc, 0.0, 1.0)
        return enc.reshape(x.shape[0], -1)

class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_f, out_f, k=16):
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_f, out_f, bias=False)
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        self.bias = nn.Parameter(torch.zeros(k, out_f))
        nn.init.normal_(self.r, mean=1.0, std=0.05)
        nn.init.normal_(self.s, mean=1.0, std=0.05)

    def forward(self, x):
        # x: [B, K, in_f]
        h = self.linear(x * self.r.unsqueeze(0))
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

class TabMNet(nn.Module):
    def __init__(self, bin_edges, d_block=192, n_blocks=3, k=16, dropout=0.20):
        super().__init__()
        self.k = k
        self.ple = PLEEncoder(bin_edges)
        in_dim = self.ple.n_features * self.ple.n_bins
        self.in_proj = BatchEnsembleLinear(in_dim, d_block, k=k)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(nn.ModuleDict({
                "norm": nn.LayerNorm(d_block),
                "fc": BatchEnsembleLinear(d_block, d_block, k=k),
                "drop": nn.Dropout(dropout),
            }))
        self.out_norm = nn.LayerNorm(d_block)
        self.head = BatchEnsembleLinear(d_block, 1, k=k)

    def forward(self, x):
        z = self.ple(x)
        h = z.unsqueeze(1).expand(-1, self.k, -1)
        h = F.silu(self.in_proj(h))
        for blk in self.blocks:
            h = h + blk["drop"](F.silu(blk["fc"](blk["norm"](h))))
        logits = self.head(self.out_norm(h)).squeeze(-1)  # [B, K]
        return logits

def compute_ple_edges(X_tr, n_bins=8):
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(X_tr, qs, axis=0).T.astype(np.float32)  # [F, n_bins+1]
    # Ensure strictly non-zero width
    for j in range(edges.shape[0]):
        for b in range(1, edges.shape[1]):
            if edges[j, b] <= edges[j, b - 1]:
                edges[j, b] = edges[j, b - 1] + 1e-4
    return torch.tensor(edges, dtype=torch.float32)

def train_tabm_fold(X_tr, y_tr, X_va, y_va, X_te=None, d_block=192, dropout=0.20, lr=1.5e-3,
                    pos_weight_val=1.0, epochs=32, batch_size=512, k=16, seed=SEED):
    torch.manual_seed(seed)
    edges = compute_ple_edges(X_tr, n_bins=8).to(DEVICE)
    model = TabMNet(edges, d_block=d_block, n_blocks=3, k=k, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pw = torch.tensor([pos_weight_val], dtype=torch.float32, device=DEVICE)

    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)

    best_auc, best_va_p, best_state = -1.0, None, None
    patience, wait = 6, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)  # [B, K]
            yb_k = yb.unsqueeze(1).expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, yb_k, pos_weight=pw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_p = torch.sigmoid(va_logits).mean(dim=1).cpu().numpy()
        auc = float(roc_auc_score(y_va, va_p))
        if auc > best_auc + 1e-5:
            best_auc = auc
            best_va_p = va_p.copy()
            best_state = {k_s: v_s.detach().cpu().clone() for k_s, v_s in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    te_p = None
    if X_te is not None:
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            X_te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)
            te_p = torch.sigmoid(model(X_te_t)).mean(dim=1).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return best_va_p, te_p, best_auc

# Inner HPO for D1_TabM
t0 = time.time()
fc1 = FOLD_CACHE[1]
in_tr, in_va = make_inner_split(fc1["y_tr"], test_size=0.20, seed=SEED + 201)
d1_grid = [
    {"d_block": 192, "dropout": 0.20, "lr": 1.5e-3, "pos_weight_val": 1.0},
    {"d_block": 256, "dropout": 0.25, "lr": 1.2e-3, "pos_weight_val": 1.0},
    {"d_block": 192, "dropout": 0.25, "lr": 1.5e-3, "pos_weight_val": 2.08},
]
best_d1_cfg, best_d1_auc = d1_grid[0], -1.0
for ti, cfg in enumerate(d1_grid):
    _, _, auc_in = train_tabm_fold(
        fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr], fc1["X_tr_rg"][in_va], fc1["y_tr"][in_va],
        epochs=DL_EPOCHS_HPO, batch_size=DL_BATCH, k=TABM_K, seed=SEED + ti, **cfg
    )
    HPO_ROWS.append({"Model": "D1_TabM_PLE_BatchEns_Tuned", "Trial": ti, "Params": str(cfg), "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_d1_auc:
        best_d1_auc, best_d1_cfg = auc_in, cfg

oof_d1 = np.zeros(len(y_all), dtype=np.float64)
test_d1 = np.zeros(len(id_test), dtype=np.float64)
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    va_p, te_p, _ = train_tabm_fold(
        fc["X_tr_rg"], fc["y_tr"], fc["X_va_rg"], fc["y_va"], fc["X_te_rg"],
        epochs=DL_EPOCHS_FULL, batch_size=DL_BATCH, k=TABM_K, seed=SEED + f_id * 17, **best_d1_cfg
    )
    if best_d1_cfg["pos_weight_val"] != 1.0:
        # Calibrate back to natural prior via analytical logit shift
        shift = -math.log(best_d1_cfg["pos_weight_val"])
        va_p = expit(logit(clip_prob(va_p)) + shift)
        te_p = expit(logit(clip_prob(te_p)) + shift)
    oof_d1[fc["va_idx"]] = va_p
    test_d1 += te_p / 5.0
register_model("D1_TabM_PLE_BatchEns_Tuned", "DeepLearning", oof_d1, test_d1, time.time() - t0, str(best_d1_cfg))

# --- D2: RealMLP (NeurIPS 2024 pytabkit with faithful PyTorch GPU fallback) ---
class RealMLPFallbackNet(nn.Module):
    """Faithful RealMLP-inspired architecture: Learnable Feature Scaling + Mish + NTK Linear + Cosine."""
    def __init__(self, in_dim, hidden=256, dropout=0.15):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(in_dim))
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, hidden // 2)
        self.ln3 = nn.LayerNorm(hidden // 2)
        self.head = nn.Linear(hidden // 2, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = x * self.scale
        h1 = self.drop(F.mish(self.ln1(self.fc1(h))))
        h2 = h1 + self.drop(F.mish(self.ln2(self.fc2(h1))))
        h3 = self.drop(F.mish(self.ln3(self.fc3(h2))))
        return self.head(h3).squeeze(-1)

def train_realmlp_fallback(X_tr, y_tr, X_va, y_va, X_te=None, hidden=256, dropout=0.15, lr=2e-3,
                           label_smooth=0.02, epochs=32, batch_size=512, seed=SEED):
    torch.manual_seed(seed)
    model = RealMLPFallbackNet(X_tr.shape[1], hidden=hidden, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)

    best_auc, best_va_p, best_state = -1.0, None, None
    patience, wait = 6, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            yb_s = yb * (1.0 - label_smooth) + 0.5 * label_smooth
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb_s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_p = torch.sigmoid(model(X_va_t)).cpu().numpy()
        auc = float(roc_auc_score(y_va, va_p))
        if auc > best_auc + 1e-5:
            best_auc, best_va_p = auc, va_p.copy()
            best_state = {k_s: v_s.detach().cpu().clone() for k_s, v_s in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    te_p = None
    if X_te is not None:
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_p = torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32, device=DEVICE))).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return best_va_p, te_p, best_auc

t0 = time.time()
used_pytabkit = False
if HAS_PYTABKIT:
    try:
        from pytabkit import RealMLP_TD_Classifier
        d2_grid = [
            {"n_epochs": 48, "lr": 0.04, "p_drop": 0.15},
            {"n_epochs": 64, "lr": 0.03, "p_drop": 0.25},
        ]
        best_d2_cfg, best_d2_auc = d2_grid[0], -1.0
        for ti, cfg in enumerate(d2_grid):
            clf = RealMLP_TD_Classifier(device=str(DEVICE), random_state=SEED + ti, verbosity=0, **cfg)
            clf.fit(fc1["X_tr_raw"][in_tr], fc1["y_tr"][in_tr], X_val=fc1["X_tr_raw"][in_va], y_val=fc1["y_tr"][in_va])
            p_in = clf.predict_proba(fc1["X_tr_raw"][in_va])[:, 1]
            auc_in = float(roc_auc_score(fc1["y_tr"][in_va], p_in))
            HPO_ROWS.append({"Model": "D2_RealMLP_Tuned", "Trial": ti, "Params": f"pytabkit {cfg}", "Inner_AUC": auc_in, "Note": "OK"})
            if auc_in > best_d2_auc:
                best_d2_auc, best_d2_cfg = auc_in, cfg
            del clf
            torch.cuda.empty_cache()

        oof_d2 = np.zeros(len(y_all), dtype=np.float64)
        test_d2 = np.zeros(len(id_test), dtype=np.float64)
        for f_id in range(1, 6):
            fc = FOLD_CACHE[f_id]
            clf = RealMLP_TD_Classifier(device=str(DEVICE), random_state=SEED + f_id, verbosity=0, **best_d2_cfg)
            clf.fit(fc["X_tr_raw"], fc["y_tr"], X_val=fc["X_va_raw"], y_val=fc["y_va"])
            oof_d2[fc["va_idx"]] = clf.predict_proba(fc["X_va_raw"])[:, 1]
            test_d2 += clf.predict_proba(fc["X_te_raw"])[:, 1] / 5.0
            del clf
            torch.cuda.empty_cache()
        used_pytabkit = True
        register_model("D2_RealMLP_Tuned", "DeepLearning", oof_d2, test_d2, time.time() - t0, f"pytabkit {best_d2_cfg}")
    except Exception as e:
        print(f"[D2] pytabkit failed ({e}), switching to PyTorch RealMLP fallback.", flush=True)

if not used_pytabkit:
    d2_grid = [
        {"hidden": 256, "dropout": 0.15, "lr": 2e-3, "label_smooth": 0.02},
        {"hidden": 384, "dropout": 0.25, "lr": 1.5e-3, "label_smooth": 0.03},
        {"hidden": 256, "dropout": 0.20, "lr": 1.2e-3, "label_smooth": 0.00},
    ]
    best_d2_cfg, best_d2_auc = d2_grid[0], -1.0
    for ti, cfg in enumerate(d2_grid):
        _, _, auc_in = train_realmlp_fallback(
            fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr], fc1["X_tr_rg"][in_va], fc1["y_tr"][in_va],
            epochs=DL_EPOCHS_HPO, batch_size=DL_BATCH, seed=SEED + ti, **cfg
        )
        HPO_ROWS.append({"Model": "D2_RealMLP_Tuned", "Trial": ti, "Params": f"torch_fallback {cfg}", "Inner_AUC": auc_in, "Note": "OK"})
        if auc_in > best_d2_auc:
            best_d2_auc, best_d2_cfg = auc_in, cfg
    oof_d2 = np.zeros(len(y_all), dtype=np.float64)
    test_d2 = np.zeros(len(id_test), dtype=np.float64)
    for f_id in range(1, 6):
        fc = FOLD_CACHE[f_id]
        va_p, te_p, _ = train_realmlp_fallback(
            fc["X_tr_rg"], fc["y_tr"], fc["X_va_rg"], fc["y_va"], fc["X_te_rg"],
            epochs=DL_EPOCHS_FULL, batch_size=DL_BATCH, seed=SEED + 100 + f_id, **best_d2_cfg
        )
        oof_d2[fc["va_idx"]] = va_p
        test_d2 += te_p / 5.0
    register_model("D2_RealMLP_Tuned", "DeepLearning", oof_d2, test_d2, time.time() - t0, f"torch_fallback {best_d2_cfg}")

# --- D3: Residual TabMLP with Tuned Focal Loss + In-Fold Platt Calibration ---
class ResTabMLPNet(nn.Module):
    def __init__(self, in_dim, hidden=256, dropout=0.25):
        super().__init__()
        self.in_fc = nn.Linear(in_dim, hidden)
        self.b1 = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.b3 = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        h = self.in_fc(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = h + self.b3(h)
        return self.head(h).squeeze(-1)

def focal_bce_with_logits(logits, targets, alpha=0.35, gamma=1.5):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return (alpha_t * ((1.0 - pt) ** gamma) * bce).mean()

def train_resmlp_focal(X_tr, y_tr, X_va, y_va, X_te=None, alpha=0.35, gamma=1.5, dropout=0.25,
                       lr=1.5e-3, epochs=32, batch_size=512, seed=SEED):
    torch.manual_seed(seed)
    model = ResTabMLPNet(X_tr.shape[1], hidden=256, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)

    best_auc, best_va_l, best_state = -1.0, None, None
    patience, wait = 6, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = focal_bce_with_logits(model(xb), yb, alpha=alpha, gamma=gamma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_l = model(X_va_t).cpu().numpy()
        auc = float(roc_auc_score(y_va, va_l))
        if auc > best_auc + 1e-5:
            best_auc, best_va_l = auc, va_l.copy()
            best_state = {k_s: v_s.detach().cpu().clone() for k_s, v_s in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_l = model(X_tr_t).cpu().numpy()
        te_l = model(torch.tensor(X_te, dtype=torch.float32, device=DEVICE)).cpu().numpy() if X_te is not None else None
    platt = fit_platt(tr_l, y_tr)
    va_p = apply_platt(platt, best_va_l)
    te_p = apply_platt(platt, te_l) if te_l is not None else None
    del model
    torch.cuda.empty_cache()
    return va_p, te_p, best_auc

t0 = time.time()
d3_grid = [
    {"alpha": 0.35, "gamma": 1.0, "dropout": 0.25},
    {"alpha": 0.45, "gamma": 1.5, "dropout": 0.25},
    {"alpha": 0.50, "gamma": 2.0, "dropout": 0.30},
]
best_d3_cfg, best_d3_auc = d3_grid[0], -1.0
for ti, cfg in enumerate(d3_grid):
    _, _, auc_in = train_resmlp_focal(
        fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr], fc1["X_tr_rg"][in_va], fc1["y_tr"][in_va],
        epochs=DL_EPOCHS_HPO, batch_size=DL_BATCH, seed=SEED + ti, **cfg
    )
    HPO_ROWS.append({"Model": "D3_ResTabMLP_Focal_Tuned", "Trial": ti, "Params": str(cfg), "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_d3_auc:
        best_d3_auc, best_d3_cfg = auc_in, cfg

oof_d3 = np.zeros(len(y_all), dtype=np.float64)
test_d3 = np.zeros(len(id_test), dtype=np.float64)
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    va_p, te_p, _ = train_resmlp_focal(
        fc["X_tr_rg"], fc["y_tr"], fc["X_va_rg"], fc["y_va"], fc["X_te_rg"],
        epochs=DL_EPOCHS_FULL, batch_size=DL_BATCH, seed=SEED + 200 + f_id, **best_d3_cfg
    )
    oof_d3[fc["va_idx"]] = va_p
    test_d3 += te_p / 5.0
register_model("D3_ResTabMLP_Focal_Tuned", "DeepLearning", oof_d3, test_d3, time.time() - t0, str(best_d3_cfg))

# ==============================================================================
# BLOCK K: UPGRADED KERNEL SVM & SVR SUITE (Primal dual=False + SMOTE-NC + Exact BalBag)
# ==============================================================================
print("\n" + "=" * 72, flush=True)
print("[BLOCK K] Upgraded Multi-Gamma Nystroem SVM/SVR, SMOTE-NC SVM, Exact BalBag RBF-SVC/SVR", flush=True)
print("=" * 72, flush=True)

def build_multigamma_nystroem(X_tr, X_va, X_te=None, n_comp=350, seed=SEED):
    g0 = 1.0 / X_tr.shape[1]
    gammas = [0.4 * g0, 1.0 * g0, 2.2 * g0]
    tr_parts, va_parts, te_parts = [], [], []
    for gi, g in enumerate(gammas):
        nys = Nystroem(kernel="rbf", gamma=g, n_components=n_comp, random_state=seed + gi * 13)
        tr_parts.append(nys.fit_transform(X_tr).astype(np.float32))
        va_parts.append(nys.transform(X_va).astype(np.float32))
        if X_te is not None:
            te_parts.append(nys.transform(X_te).astype(np.float32))
    Z_tr = np.hstack(tr_parts)
    Z_va = np.hstack(va_parts)
    Z_te = np.hstack(te_parts) if X_te is not None else None
    return Z_tr, Z_va, Z_te

# Precompute Multi-Gamma Nystroem (1,050 dims) on inner split & per-fold for K1, K2, NP2
Z_in_tr, Z_in_va, _ = build_multigamma_nystroem(fc1["X_tr_rg"][in_tr], fc1["X_tr_rg"][in_va], n_comp=350, seed=SEED)

# --- K1: Multi-Gamma Nystroem LinearSVC (Primal dual=False) ---
t0 = time.time()
k1_grid = [0.01, 0.05, 0.2, 1.0]
best_k1_c, best_k1_auc = 0.05, -1.0
for ti, c_val in enumerate(k1_grid):
    clf = LinearSVC(C=c_val, class_weight="balanced", dual=False, max_iter=2000, random_state=SEED)
    clf.fit(Z_in_tr, fc1["y_tr"][in_tr])
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], clf.decision_function(Z_in_va)))
    HPO_ROWS.append({"Model": "K1_MultiGamma_Nys_SVC_Tuned", "Trial": ti, "Params": f"C={c_val}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_k1_auc:
        best_k1_auc, best_k1_c = auc_in, c_val

# --- K2: Multi-Gamma Nystroem LinearSVR (Primal Trust-Region Newton dual=False) ---
k2_grid = [(0.01, 0.01), (0.05, 0.01), (0.2, 0.05), (1.0, 0.05)]
best_k2_cfg, best_k2_auc = (0.05, 0.01), -1.0
for ti, (c_val, eps_v) in enumerate(k2_grid):
    reg = LinearSVR(C=c_val, epsilon=eps_v, loss="squared_epsilon_insensitive", dual=False, max_iter=2000, random_state=SEED)
    reg.fit(Z_in_tr, fc1["y_tr"][in_tr].astype(np.float64))
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], reg.predict(Z_in_va)))
    HPO_ROWS.append({"Model": "K2_MultiGamma_Nys_SVR_Tuned", "Trial": ti, "Params": f"C={c_val},eps={eps_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_k2_auc:
        best_k2_auc, best_k2_cfg = auc_in, (c_val, eps_v)

# --- NP2: Multi-Gamma Nystroem KernelRidge (Closed-form Ridge) ---
np2_grid = [1.0, 10.0, 50.0, 200.0]
best_np2_a, best_np2_auc = 10.0, -1.0
for ti, alpha_v in enumerate(np2_grid):
    rr = Ridge(alpha=alpha_v, random_state=SEED)
    rr.fit(Z_in_tr, fc1["y_tr"][in_tr].astype(np.float64))
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], rr.predict(Z_in_va)))
    HPO_ROWS.append({"Model": "NP2_MultiGamma_KRR_Tuned", "Trial": ti, "Params": f"alpha={alpha_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_np2_auc:
        best_np2_auc, best_np2_a = auc_in, alpha_v

del Z_in_tr, Z_in_va
gc.collect()

# Run 5-fold CV jointly for K1, K2, NP2 sharing the exact in-fold Multi-Gamma Nystroem transform!
oof_k1, test_k1 = np.zeros(len(y_all)), np.zeros(len(id_test))
oof_k2, test_k2 = np.zeros(len(y_all)), np.zeros(len(id_test))
oof_np2, test_np2 = np.zeros(len(y_all)), np.zeros(len(id_test))
t_k12 = time.time()
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    Z_tr, Z_va, Z_te = build_multigamma_nystroem(fc["X_tr_rg"], fc["X_va_rg"], fc["X_te_rg"], n_comp=350, seed=SEED + f_id)

    # K1 SVC
    svc = LinearSVC(C=best_k1_c, class_weight="balanced", dual=False, max_iter=2000, random_state=SEED + f_id)
    svc.fit(Z_tr, fc["y_tr"])
    pl1 = fit_platt(svc.decision_function(Z_tr), fc["y_tr"])
    oof_k1[fc["va_idx"]] = apply_platt(pl1, svc.decision_function(Z_va))
    test_k1 += apply_platt(pl1, svc.decision_function(Z_te)) / 5.0

    # K2 SVR
    svr = LinearSVR(C=best_k2_cfg[0], epsilon=best_k2_cfg[1], loss="squared_epsilon_insensitive", dual=False, max_iter=2000, random_state=SEED + f_id)
    svr.fit(Z_tr, fc["y_tr"].astype(np.float64))
    pl2 = fit_platt(svr.predict(Z_tr), fc["y_tr"])
    oof_k2[fc["va_idx"]] = apply_platt(pl2, svr.predict(Z_va))
    test_k2 += apply_platt(pl2, svr.predict(Z_te)) / 5.0

    # NP2 KRR
    krr = Ridge(alpha=best_np2_a, random_state=SEED + f_id)
    krr.fit(Z_tr, fc["y_tr"].astype(np.float64))
    pl3 = fit_platt(krr.predict(Z_tr), fc["y_tr"])
    oof_np2[fc["va_idx"]] = apply_platt(pl3, krr.predict(Z_va))
    test_np2 += apply_platt(pl3, krr.predict(Z_te)) / 5.0

    del Z_tr, Z_va, Z_te
    gc.collect()

dt_k12 = (time.time() - t_k12) / 3.0
register_model("K1_MultiGamma_Nys_SVC_Tuned", "KernelSVM", oof_k1, test_k1, dt_k12, f"C={best_k1_c}, 3x350 Nys")
register_model("K2_MultiGamma_Nys_SVR_Tuned", "KernelSVR", oof_k2, test_k2, dt_k12, f"C={best_k2_cfg[0]},eps={best_k2_cfg[1]}, 3x350 Nys")
register_model("NP2_MultiGamma_KRR_Tuned", "NonParametric", oof_np2, test_np2, dt_k12, f"alpha={best_np2_a}, 3x350 Nys")

# --- K3: Stratum-Locked SMOTE-NC + Nystroem SVC ---
if HAS_IMBLEARN:
    from imblearn.over_sampling import SMOTE
    t0 = time.time()
    idx_z8 = FEAT_NAMES.index("is_x8_zero")

    def stratum_smote_rg(X_rg, y_in, z8_raw, sampling_ratio=0.60, seed_i=SEED):
        # Apply SMOTE separately inside X8==0 and X8>0 strata to preserve zero-inflation boundary!
        Xs_out, ys_out = [], []
        for s_val in (0, 1):
            m = (z8_raw == s_val)
            Xm, ym = X_rg[m], y_in[m]
            n_pos = int(ym.sum())
            n_neg = int((ym == 0).sum())
            target_pos = int(min(n_neg, max(n_pos, round(n_neg * sampling_ratio))))
            if n_pos >= 10 and target_pos > n_pos:
                sm = SMOTE(sampling_strategy={1: target_pos}, k_neighbors=5, random_state=seed_i + s_val)
                Xr, yr = sm.fit_resample(Xm, ym)
                Xs_out.append(Xr.astype(np.float32))
                ys_out.append(yr.astype(np.int32))
            else:
                Xs_out.append(Xm.astype(np.float32))
                ys_out.append(ym.astype(np.int32))
        return np.vstack(Xs_out), np.concatenate(ys_out)

    z8_in_tr = (fc1["X_tr_raw"][in_tr, idx_z8] > 0.5).astype(np.int32)
    X_sm_in, y_sm_in = stratum_smote_rg(fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr], z8_in_tr, 0.60, SEED)
    nys_in = Nystroem(kernel="rbf", gamma=1.0 / N_FEATS, n_components=600, random_state=SEED)
    Z_sm_tr = nys_in.fit_transform(X_sm_in).astype(np.float32)
    Z_sm_va = nys_in.transform(fc1["X_tr_rg"][in_va]).astype(np.float32)

    best_k3_c, best_k3_auc = 0.05, -1.0
    for ti, c_val in enumerate([0.01, 0.05, 0.2, 1.0]):
        clf = LinearSVC(C=c_val, dual=False, max_iter=2000, random_state=SEED)
        clf.fit(Z_sm_tr, y_sm_in)
        auc_in = float(roc_auc_score(fc1["y_tr"][in_va], clf.decision_function(Z_sm_va)))
        HPO_ROWS.append({"Model": "K3_StratumSMOTE_Nys_SVC_Tuned", "Trial": ti, "Params": f"C={c_val}", "Inner_AUC": auc_in, "Note": "OK"})
        if auc_in > best_k3_auc:
            best_k3_auc, best_k3_c = auc_in, c_val

    oof_k3, test_k3 = np.zeros(len(y_all)), np.zeros(len(id_test))
    for f_id in range(1, 6):
        fc = FOLD_CACHE[f_id]
        z8_f = (fc["X_tr_raw"][:, idx_z8] > 0.5).astype(np.int32)
        X_sm, y_sm = stratum_smote_rg(fc["X_tr_rg"], fc["y_tr"], z8_f, 0.60, SEED + f_id)
        nys = Nystroem(kernel="rbf", gamma=1.0 / N_FEATS, n_components=600, random_state=SEED + f_id)
        Z_sm = nys.fit_transform(X_sm).astype(np.float32)
        Z_tr_nat = nys.transform(fc["X_tr_rg"]).astype(np.float32)
        Z_va_nat = nys.transform(fc["X_va_rg"]).astype(np.float32)
        Z_te_nat = nys.transform(fc["X_te_rg"]).astype(np.float32)
        clf = LinearSVC(C=best_k3_c, dual=False, max_iter=2000, random_state=SEED + f_id)
        clf.fit(Z_sm, y_sm)
        # Calibrate on natural training distribution to restore prior!
        pl = fit_platt(clf.decision_function(Z_tr_nat), fc["y_tr"])
        oof_k3[fc["va_idx"]] = apply_platt(pl, clf.decision_function(Z_va_nat))
        test_k3 += apply_platt(pl, clf.decision_function(Z_te_nat)) / 5.0
    register_model("K3_StratumSMOTE_Nys_SVC_Tuned", "KernelSVM", oof_k3, test_k3, time.time() - t0, f"C={best_k3_c}, StratumSMOTE 0.60")

# --- K4 & K5: Exact Kernel RBF-SVC & RBF-SVR via Balanced 1:1 Bagging (M=6 bags x 4,400 rows) ---
def sample_bal_idx(y, n_per_cls, seed_i):
    r = np.random.RandomState(seed_i)
    p = r.choice(np.where(y == 1)[0], size=min(n_per_cls, int((y == 1).sum())), replace=False)
    n = r.choice(np.where(y == 0)[0], size=min(n_per_cls, int((y == 0).sum())), replace=False)
    idx = np.concatenate([p, n])
    r.shuffle(idx)
    return idx

t0 = time.time()
b_idx_in = sample_bal_idx(fc1["y_tr"][in_tr], 2000, SEED + 41)
k4_grid = [(0.5, "scale"), (2.0, "scale"), (5.0, "scale"), (2.0, 0.01)]
best_k4_cfg, best_k4_auc = (2.0, "scale"), -1.0
for ti, (c_v, g_v) in enumerate(k4_grid):
    clf = SVC(C=c_v, gamma=g_v, kernel="rbf", cache_size=500)
    clf.fit(fc1["X_tr_rg"][in_tr][b_idx_in], fc1["y_tr"][in_tr][b_idx_in])
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], clf.decision_function(fc1["X_tr_rg"][in_va])))
    HPO_ROWS.append({"Model": "K4_Exact_BalBag_RBF_SVC_Tuned", "Trial": ti, "Params": f"C={c_v},g={g_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_k4_auc:
        best_k4_auc, best_k4_cfg = auc_in, (c_v, g_v)

oof_k4, test_k4 = np.zeros(len(y_all)), np.zeros(len(id_test))
n_bags_k4 = 6
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    va_sc, te_sc, tr_sc = [], [], []
    tr_sub_idx = np.arange(0, len(fc["y_tr"]), 4)
    for b in range(n_bags_k4):
        bi = sample_bal_idx(fc["y_tr"], 2200, SEED + 400 + f_id * 19 + b)
        clf = SVC(C=best_k4_cfg[0], gamma=best_k4_cfg[1], kernel="rbf", cache_size=500)
        clf.fit(fc["X_tr_rg"][bi], fc["y_tr"][bi])
        tr_sc.append(clf.decision_function(fc["X_tr_rg"][tr_sub_idx]))
        va_sc.append(clf.decision_function(fc["X_va_rg"]))
        te_sc.append(clf.decision_function(fc["X_te_rg"]))
    pl = fit_platt(np.mean(tr_sc, axis=0), fc["y_tr"][tr_sub_idx])
    oof_k4[fc["va_idx"]] = apply_platt(pl, np.mean(va_sc, axis=0))
    test_k4 += apply_platt(pl, np.mean(te_sc, axis=0)) / 5.0
register_model("K4_Exact_BalBag_RBF_SVC_Tuned", "KernelSVM", oof_k4, test_k4, time.time() - t0, f"C={best_k4_cfg[0]},g={best_k4_cfg[1]}, M={n_bags_k4}")

t0 = time.time()
k5_grid = [(0.5, 0.05), (2.0, 0.05), (5.0, 0.10)]
best_k5_cfg, best_k5_auc = (2.0, 0.05), -1.0
for ti, (c_v, e_v) in enumerate(k5_grid):
    reg = SVR(C=c_v, epsilon=e_v, kernel="rbf", gamma="scale", cache_size=500)
    reg.fit(fc1["X_tr_rg"][in_tr][b_idx_in], fc1["y_tr"][in_tr][b_idx_in].astype(np.float64))
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], reg.predict(fc1["X_tr_rg"][in_va])))
    HPO_ROWS.append({"Model": "K5_Exact_BalBag_RBF_SVR_Tuned", "Trial": ti, "Params": f"C={c_v},eps={e_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_k5_auc:
        best_k5_auc, best_k5_cfg = auc_in, (c_v, e_v)

oof_k5, test_k5 = np.zeros(len(y_all)), np.zeros(len(id_test))
n_bags_k5 = 6
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    va_sc, te_sc, tr_sc = [], [], []
    tr_sub_idx = np.arange(0, len(fc["y_tr"]), 4)
    for b in range(n_bags_k5):
        bi = sample_bal_idx(fc["y_tr"], 2200, SEED + 500 + f_id * 19 + b)
        reg = SVR(C=best_k5_cfg[0], epsilon=best_k5_cfg[1], kernel="rbf", gamma="scale", cache_size=500)
        reg.fit(fc["X_tr_rg"][bi], fc["y_tr"][bi].astype(np.float64))
        tr_sc.append(reg.predict(fc["X_tr_rg"][tr_sub_idx]))
        va_sc.append(reg.predict(fc["X_va_rg"]))
        te_sc.append(reg.predict(fc["X_te_rg"]))
    pl = fit_platt(np.mean(tr_sc, axis=0), fc["y_tr"][tr_sub_idx])
    oof_k5[fc["va_idx"]] = apply_platt(pl, np.mean(va_sc, axis=0))
    test_k5 += apply_platt(pl, np.mean(te_sc, axis=0)) / 5.0
register_model("K5_Exact_BalBag_RBF_SVR_Tuned", "KernelSVR", oof_k5, test_k5, time.time() - t0, f"C={best_k5_cfg[0]},eps={best_k5_cfg[1]}, M={n_bags_k5}")

# ==============================================================================
# BLOCK NP & P: TUNED NON-PARAMETRIC & CALIBRATED PARAMETRIC SUITE
# ==============================================================================
print("\n" + "=" * 72, flush=True)
print("[BLOCK NP & P] Tuned Spline-GAM, Multi-Scale Brute KNN, ElasticNet, Shrinkage-LDA, RegQDA, GNB", flush=True)
print("=" * 72, flush=True)

# --- NP1: Tuned Spline-GAM (Natural & Balanced) ---
t0 = time.time()
np1_grid = [
    {"n_knots": 5, "C": 0.10, "cw": None},
    {"n_knots": 7, "C": 0.10, "cw": None},
    {"n_knots": 7, "C": 0.50, "cw": None},
    {"n_knots": 7, "C": 0.10, "cw": "balanced"},
    {"n_knots": 9, "C": 0.05, "cw": "balanced"},
]
best_np1_cfg, best_np1_auc = np1_grid[0], -1.0
for ti, cfg in enumerate(np1_grid):
    sp = SplineTransformer(n_knots=cfg["n_knots"], degree=3, include_bias=False)
    S_tr = sp.fit_transform(fc1["X_tr_rg"][in_tr])
    S_va = sp.transform(fc1["X_tr_rg"][in_va])
    lr = LogisticRegression(C=cfg["C"], class_weight=cfg["cw"], solver="lbfgs", max_iter=500)
    lr.fit(S_tr, fc1["y_tr"][in_tr])
    p_in = lr.predict_proba(S_va)[:, 1]
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], p_in))
    HPO_ROWS.append({"Model": "NP1_Spline_GAM_Tuned", "Trial": ti, "Params": str(cfg), "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_np1_auc:
        best_np1_auc, best_np1_cfg = auc_in, cfg

oof_np1, test_np1 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    sp = SplineTransformer(n_knots=best_np1_cfg["n_knots"], degree=3, include_bias=False)
    S_tr = sp.fit_transform(fc["X_tr_rg"])
    S_va = sp.transform(fc["X_va_rg"])
    S_te = sp.transform(fc["X_te_rg"])
    lr = LogisticRegression(C=best_np1_cfg["C"], class_weight=best_np1_cfg["cw"], solver="lbfgs", max_iter=500)
    lr.fit(S_tr, fc["y_tr"])
    va_p = lr.predict_proba(S_va)[:, 1]
    te_p = lr.predict_proba(S_te)[:, 1]
    if best_np1_cfg["cw"] == "balanced":
        va_p = bayes_prior_shift(va_p, float(fc["y_tr"].mean()), 0.5)
        te_p = bayes_prior_shift(te_p, float(fc["y_tr"].mean()), 0.5)
    oof_np1[fc["va_idx"]] = va_p
    test_np1 += te_p / 5.0
register_model("NP1_Spline_GAM_Tuned", "NonParametric", oof_np1, test_np1, time.time() - t0, str(best_np1_cfg))

# --- NP3: Tuned Multi-Scale Brute-Force KNN (OpenBLAS GEMM) ---
t0 = time.time()
# Select top-24 features by absolute point-biserial correlation on Fold 1 inner tr
corrs = np.abs(np.array([np.corrcoef(fc1["X_tr_rg"][in_tr, j], fc1["y_tr"][in_tr])[0, 1] for j in range(N_FEATS)]))
corrs = np.nan_to_num(corrs, nan=0.0)
TOP24_IDX = np.argsort(corrs)[::-1][:24]

np3_grid = [(45, "euclidean"), (95, "euclidean"), (160, "euclidean"), (95, "manhattan")]
best_np3_cfg, best_np3_auc = (95, "euclidean"), -1.0
for ti, (k_v, m_v) in enumerate(np3_grid):
    knn = KNeighborsClassifier(n_neighbors=k_v, metric=m_v, weights="distance", algorithm="brute", n_jobs=-1)
    knn.fit(fc1["X_tr_rg"][in_tr][:, TOP24_IDX], fc1["y_tr"][in_tr])
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], knn.predict_proba(fc1["X_tr_rg"][in_va][:, TOP24_IDX])[:, 1]))
    HPO_ROWS.append({"Model": "NP3_KNN_MultiScale_Tuned", "Trial": ti, "Params": f"k={k_v},metric={m_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_np3_auc:
        best_np3_auc, best_np3_cfg = auc_in, (k_v, m_v)

oof_np3, test_np3 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    knn = KNeighborsClassifier(n_neighbors=best_np3_cfg[0], metric=best_np3_cfg[1], weights="distance", algorithm="brute", n_jobs=-1)
    knn.fit(fc["X_tr_rg"][:, TOP24_IDX], fc["y_tr"])
    oof_np3[fc["va_idx"]] = knn.predict_proba(fc["X_va_rg"][:, TOP24_IDX])[:, 1]
    test_np3 += knn.predict_proba(fc["X_te_rg"][:, TOP24_IDX])[:, 1] / 5.0
register_model("NP3_KNN_MultiScale_Tuned", "NonParametric", oof_np3, test_np3, time.time() - t0, f"k={best_np3_cfg[0]},metric={best_np3_cfg[1]}")

# --- P1: Tuned Regularized Logistic Regression (L2/Balanced) ---
t0 = time.time()
p1_grid = [
    {"C": 0.01, "cw": None},
    {"C": 0.10, "cw": None},
    {"C": 1.00, "cw": None},
    {"C": 0.10, "cw": "balanced"},
]
best_p1_cfg, best_p1_auc = p1_grid[1], -1.0
for ti, cfg in enumerate(p1_grid):
    lr = LogisticRegression(C=cfg["C"], class_weight=cfg["cw"], solver="lbfgs", max_iter=600)
    lr.fit(fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr])
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], lr.predict_proba(fc1["X_tr_rg"][in_va])[:, 1]))
    HPO_ROWS.append({"Model": "P1_RegLogReg_Tuned", "Trial": ti, "Params": str(cfg), "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_p1_auc:
        best_p1_auc, best_p1_cfg = auc_in, cfg

oof_p1, test_p1 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    lr = LogisticRegression(C=best_p1_cfg["C"], class_weight=best_p1_cfg["cw"], solver="lbfgs", max_iter=600)
    lr.fit(fc["X_tr_rg"], fc["y_tr"])
    va_p = lr.predict_proba(fc["X_va_rg"])[:, 1]
    te_p = lr.predict_proba(fc["X_te_rg"])[:, 1]
    if best_p1_cfg["cw"] == "balanced":
        va_p = bayes_prior_shift(va_p, float(fc["y_tr"].mean()), 0.5)
        te_p = bayes_prior_shift(te_p, float(fc["y_tr"].mean()), 0.5)
    oof_p1[fc["va_idx"]] = va_p
    test_p1 += te_p / 5.0
register_model("P1_RegLogReg_Tuned", "Parametric", oof_p1, test_p1, time.time() - t0, str(best_p1_cfg))

# --- P2: Tuned Shrinkage-LDA ---
t0 = time.time()
p2_grid = ["auto", 0.05, 0.20, 0.50]
best_p2_s, best_p2_auc = "auto", -1.0
for ti, s_v in enumerate(p2_grid):
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=s_v)
    lda.fit(fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr])
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], lda.decision_function(fc1["X_tr_rg"][in_va])))
    HPO_ROWS.append({"Model": "P2_Shrinkage_LDA_Tuned", "Trial": ti, "Params": f"shrinkage={s_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_p2_auc:
        best_p2_auc, best_p2_s = auc_in, s_v

oof_p2, test_p2 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=best_p2_s)
    lda.fit(fc["X_tr_rg"], fc["y_tr"])
    pl = fit_platt(lda.decision_function(fc["X_tr_rg"]), fc["y_tr"])
    oof_p2[fc["va_idx"]] = apply_platt(pl, lda.decision_function(fc["X_va_rg"]))
    test_p2 += apply_platt(pl, lda.decision_function(fc["X_te_rg"])) / 5.0
register_model("P2_Shrinkage_LDA_Tuned", "Parametric", oof_p2, test_p2, time.time() - t0, f"shrinkage={best_p2_s}")

# --- P3: Tuned Platt-Calibrated Regularized QDA ---
t0 = time.time()
p3_grid = [0.05, 0.15, 0.35, 0.60]
best_p3_r, best_p3_auc = 0.15, -1.0
for ti, r_v in enumerate(p3_grid):
    qda = QuadraticDiscriminantAnalysis(reg_param=r_v)
    qda.fit(fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr])
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], qda.decision_function(fc1["X_tr_rg"][in_va])))
    HPO_ROWS.append({"Model": "P3_Platt_RegQDA_Tuned", "Trial": ti, "Params": f"reg_param={r_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_p3_auc:
        best_p3_auc, best_p3_r = auc_in, r_v

oof_p3, test_p3 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    qda = QuadraticDiscriminantAnalysis(reg_param=best_p3_r)
    qda.fit(fc["X_tr_rg"], fc["y_tr"])
    pl = fit_platt(qda.decision_function(fc["X_tr_rg"]), fc["y_tr"])
    oof_p3[fc["va_idx"]] = apply_platt(pl, qda.decision_function(fc["X_va_rg"]))
    test_p3 += apply_platt(pl, qda.decision_function(fc["X_te_rg"])) / 5.0
register_model("P3_Platt_RegQDA_Tuned", "Parametric", oof_p3, test_p3, time.time() - t0, f"reg_param={best_p3_r}")

# --- P4: Tuned Platt-Calibrated RankGauss GaussianNB ---
t0 = time.time()
p4_grid = [1e-9, 1e-6, 1e-3, 1e-1]
best_p4_v, best_p4_auc = 1e-3, -1.0
for ti, v_v in enumerate(p4_grid):
    gnb = GaussianNB(var_smoothing=v_v)
    gnb.fit(fc1["X_tr_rg"][in_tr], fc1["y_tr"][in_tr])
    jll = gnb.predict_log_proba(fc1["X_tr_rg"][in_va])
    sc = jll[:, 1] - jll[:, 0]
    auc_in = float(roc_auc_score(fc1["y_tr"][in_va], sc))
    HPO_ROWS.append({"Model": "P4_Platt_RankGauss_GNB_Tuned", "Trial": ti, "Params": f"var_smoothing={v_v}", "Inner_AUC": auc_in, "Note": "OK"})
    if auc_in > best_p4_auc:
        best_p4_auc, best_p4_v = auc_in, v_v

oof_p4, test_p4 = np.zeros(len(y_all)), np.zeros(len(id_test))
for f_id in range(1, 6):
    fc = FOLD_CACHE[f_id]
    gnb = GaussianNB(var_smoothing=best_p4_v)
    gnb.fit(fc["X_tr_rg"], fc["y_tr"])
    tr_j = gnb.predict_log_proba(fc["X_tr_rg"])
    va_j = gnb.predict_log_proba(fc["X_va_rg"])
    te_j = gnb.predict_log_proba(fc["X_te_rg"])
    pl = fit_platt(tr_j[:, 1] - tr_j[:, 0], fc["y_tr"])
    oof_p4[fc["va_idx"]] = apply_platt(pl, va_j[:, 1] - va_j[:, 0])
    test_p4 += apply_platt(pl, te_j[:, 1] - te_j[:, 0]) / 5.0
register_model("P4_Platt_RankGauss_GNB_Tuned", "Parametric", oof_p4, test_p4, time.time() - t0, f"var_smoothing={best_p4_v}")

# ==============================================================================
# SAVE 100% APACHE PARQUET ARTIFACTS (ZERO CSV!)
# ==============================================================================
OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else "modeling_script/output"
os.makedirs(OUT_DIR, exist_ok=True)

oof_df = pd.DataFrame({"ID": id_train, "Fold": folds, "Y": y_all})
test_df = pd.DataFrame({"ID": id_test})
for m_name in OOF_STORE:
    oof_df[m_name] = OOF_STORE[m_name].astype(np.float32)
    test_df[m_name] = TEST_STORE[m_name].astype(np.float32)

summary_df = pd.DataFrame(SUMMARY_ROWS).sort_values("OOF_AUC", ascending=False).reset_index(drop=True)
hpo_df = pd.DataFrame(HPO_ROWS)

oof_df.to_parquet(os.path.join(OUT_DIR, "oof_exp_020b_tabpfn_dl_kernel.parquet"), index=False)
test_df.to_parquet(os.path.join(OUT_DIR, "test_exp_020b_tabpfn_dl_kernel.parquet"), index=False)
summary_df.to_parquet(os.path.join(OUT_DIR, "exp_020b_model_summary.parquet"), index=False)
hpo_df.to_parquet(os.path.join(OUT_DIR, "exp_020b_hpo_log.parquet"), index=False)

print("\n" + "=" * 72, flush=True)
print(f"[STAGE 2 COMPLETE] Total Runtime: {(time.time() - T0_GLOBAL)/60:.2f} min | Models: {len(OOF_STORE)}", flush=True)
print("=" * 72, flush=True)
print(summary_df[["Model", "Family", "OOF_AUC", "Brier", "BA_Nested", "Mean_Prob", "OOF_Test_KS"]].to_string(index=False), flush=True)
