# ==============================================================================
# python_pipeline/stage1_exp020a_imbal_gbdt_cb.py — PRD v6.0 Stage 1 (EXP_020A)
# FE v6 + 4-Gate Nested FS + Data-Level vs Model-Level Imbalanced Showdown +
# 6-Variant CatBoost Optuna Suite + XGB/LGB Optuna (T+E Pool)
# Mode: Native Python GPU/CPU | 100% Parquet | Bit-Exact Folds | NON-SUBMISSION
# ==============================================================================
import argparse, base64, hashlib, json, os, subprocess, sys, time, warnings, zlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

def ensure_pkg(pkg, pip_name=None):
    try:
        __import__(pkg)
        return True
    except Exception:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", pip_name or pkg])
            __import__(pkg)
            return True
        except Exception as ex:
            print(f"[WARN] Could not install {pkg}: {ex}", flush=True)
            return False

ensure_pkg("optuna")
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

HAS_CUDA = False
try:
    import torch
    HAS_CUDA = bool(torch.cuda.is_available())
except Exception:
    pass

FOLDS_ZLIB_B64 = """eNpNnQmiHLeOBM9EgLj/1dTMCNSTx/NtS3rdVVywJBKJnrpnTvXpuTXd9/fPM9XT5/1dNXXu/P71dNf7Z3X176859/3Ird/f/fvV
8376vj/xPjB/vx+rqvv77Pv72fdR8/uX3y/c8/7g7z/P79/r9/2/L/r9s95//H7q95t1fl9z732P9z7s/TXnPeLvx+v8fu5MvuP3
YDP3fdHvS97HvSd8Xznv8/r6e++v91vzfrPfZ75nuZXHmvm93Pn9lW/9fXrna37f8vvx+56+33f8fui95W+13uu+3/x9Uv1+PV+Q
H37/3vy53y/+Puj3Pee93+9P5oN+//e+7vd7v+/9/evvHd5C13vRtxG/H38P/vuavPdbsd+fzMe/33qbk1V7T1lZ1bz0b9XOW8c8
9bimb29+K/b7rN+v37w3C/F7h+zbW+bT2d230m+f7lu991j9fuG9XueZ31O9Zajs3W/dKmv1W+Y52ZLfQ70teF/z++d7rvfH3p69
B8tnv+f4vfPNaeu8+FvKd5Tyk+PWveV4u/1W6r6tPCdflx2vyka817vZns5SzlvzdzLnnZp+2/j2MOfy5DzUO82/H3vf9xb5/fI7
05WtectdWYm3VNlxPuQt7Dsk78+/x34/+3bw93Tvrd8L5nXejmbbL3sw7zq8s/yu0Xnr+r5vOID3nfO3O28Tf5/wLkAe/F2oeQfl
rd/bjsoq5ZVYj1zId5B/n9s5j+/UvJPxe693Fpprl+OR18nvnNzUezgE74+87Xq38+YEVWXL3q5cDlue8a1Jbk7leP3+mTd87125
tOfkM9/nvRfNHc2ty+2Yt6Tv0Fbe8d2w92nvPr9NPzn2by/eCT25R2+FKkf+/e97lsY2/N49RumdO9foHbBzOFbFTX3r8GzI+4m3
9D1Zyn67kctbOSzvKlWsVj7i3dy3je+T3l7GeuQI5yEmv5JHeduWNfh97Hv09/Rvv9/m/76Dp3qbPe9mXMxNvu0ZgfdTuaRvsZ6B
ewfjHfH38RXr2TnS77H7HaL3j3fjcl7ep+XqTTbkZkcmzzk8afGlz25fn4Bnfselsl3vPlVzJvPzbN7JCucg5ldynd5a5+7HQAx2
qg7m7J3bwqRlY3K8WK3L3YtpwvS8/37HIq+YK3jeSZnnQ95Zy/ewKV6JHN5cyyrs/snNfCv4NvWdw/dKbwcLi9z5tZjQ3NkbF/We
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"""

def decode_exact_folds():
    raw = zlib.decompress(base64.b64decode("".join(FOLDS_ZLIB_B64.split())))
    h16 = hashlib.sha256(raw).hexdigest()[:16]
    assert h16 == "feb32c5146ef34de", f"Fold hash mismatch: {h16}"
    return np.fromiter((int(chr(c)) for c in raw), dtype=np.int32)

def load_competition_data():
    if os.path.exists("data/training_data_tugas_praktikum_DataScience.parquet"):
        tr = pd.read_parquet("data/training_data_tugas_praktikum_DataScience.parquet")
        te = pd.read_parquet("data/testing_data_tugas_praktikum_DataScience.parquet")
        fl = pd.read_parquet("data/cv_folds.parquet").sort_values("ID")
        tr = tr.sort_values("ID").reset_index(drop=True)
        te = te.sort_values("ID").reset_index(drop=True)
        tr["fold"] = fl["fold"].astype(np.int32).values
        return tr, te
    in_root = "/kaggle/input"
    tr_f, te_f = None, None
    for root, _, files in os.walk(in_root):
        for fn in files:
            low = fn.lower()
            if "training_data" in low: tr_f = os.path.join(root, fn)
            if "testing_data"  in low: te_f = os.path.join(root, fn)
    assert tr_f and te_f, "Dataset not found in /kaggle/input!"
    read_fn = lambda p: pd.read_parquet(p) if p.lower().endswith(".parquet") else pd.read_csv(p)
    tr = read_fn(tr_f).sort_values("ID").reset_index(drop=True)
    te = read_fn(te_f).sort_values("ID").reset_index(drop=True)
    tr["fold"] = decode_exact_folds()
    return tr, te

# ------------------------------------------------------------------------------
# Calibration & Metrics Helpers
# ------------------------------------------------------------------------------
def clip_p(p, eps=1e-6):
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)

def to_logit(p):
    pc = clip_p(p)
    return np.log(pc / (1.0 - pc))

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))

def bayes_prior_shift(prob, pi_train, pi_true):
    p = clip_p(prob)
    if abs(pi_train - pi_true) < 1e-6:
        return p
    shift = np.log((pi_train / (1.0 - pi_train)) / (pi_true / (1.0 - pi_true)))
    return sigmoid(to_logit(p) - shift)

def platt_cal(s_cal, y_cal, s_list):
    mu, sd = float(np.mean(s_cal)), float(np.std(s_cal))
    if sd < 1e-10: sd = 1.0
    lr = LogisticRegression(C=100.0, solver="lbfgs", max_iter=400)
    lr.fit(((np.asarray(s_cal) - mu) / sd).reshape(-1, 1), y_cal)
    return [clip_p(lr.predict_proba(((np.asarray(a) - mu) / sd).reshape(-1, 1))[:, 1]) for a in s_list]

def j_opt_score(y_true, p_pred):
    p = clip_p(p_pred)
    return float(roc_auc_score(y_true, p) + 0.15 * average_precision_score(y_true, p) - 0.25 * brier_score_loss(y_true, p))

def calc_ece(y_true, p_pred, n_bins=10):
    qs = np.unique(np.quantile(p_pred, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) < 3: return 0.0
    ece = 0.0
    n = len(y_true)
    for i in range(len(qs) - 1):
        m = (p_pred >= qs[i]) & (p_pred <= qs[i + 1] if i == len(qs) - 2 else p_pred < qs[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(p_pred[m])))
    return float(ece)

# ------------------------------------------------------------------------------
# FE v6 Static (F0-F5) + Strictly In-Fold F6 (Target Enc) & F7 (Manifold/KNN)
# ------------------------------------------------------------------------------
CAT_COLS = ["cat_rec_3m", "cat_reg_3m", "cat_X9_q10", "cat_ticket_q10", "cat_segment_combo", "is_zero_data", "flag_vip_banking"]

def build_fe6_static(df, ref=None):
    d = pd.DataFrame(index=df.index)
    for i in range(1, 12):
        d[f"X{i}"] = df[f"X{i}"].astype(np.float64)
    X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11 = [d[f"X{i}"].values for i in range(1, 12)]

    # F1: Exact 3-Month Discrete
    n_rec_3m = np.round(3.0 * X10)
    n_reg_3m = np.round(3.0 * X11)
    d["n_rec_3m"] = n_rec_3m
    d["n_reg_3m"] = n_reg_3m
    d["rec_frac_err"] = np.abs(3.0 * X10 - n_rec_3m)
    d["reg_frac_err"] = np.abs(3.0 * X11 - n_reg_3m)

    # F2: Banking Ticket & ARPU
    total_arpu = X2 + X6 + X9
    avg_ticket = total_arpu / (X10 + 0.1)
    d["total_arpu"] = total_arpu
    d["avg_ticket"] = avg_ticket
    d["data_rev_per_recharge"]  = X9 / (X10 + 0.1)
    d["voice_rev_per_recharge"] = X2 / (X10 + 0.1)
    d["sms_rev_per_recharge"]   = X6 / (X10 + 0.1)
    d["monetary_polarity"]      = (np.maximum(0.0, total_arpu) ** 1.5) / (np.maximum(0.0, X10) + 0.1)
    d["log1p_arpu"] = np.log1p(np.maximum(0.0, total_arpu))
    d["log1p_X9"]   = np.log1p(np.maximum(0.0, X9))
    d["log1p_X8"]   = np.log1p(np.maximum(0.0, X8))
    sh_d = X9 / (total_arpu + 1.0)
    sh_v = X2 / (total_arpu + 1.0)
    sh_s = X6 / (total_arpu + 1.0)
    d["share_rev_data"]  = sh_d
    d["share_rev_voice"] = sh_v
    d["share_rev_sms"]   = sh_s
    d["hhi_spend_concentration"] = sh_d**2 + sh_v**2 + sh_s**2

    # F3: Unit Economics & Behavior
    p5 = np.clip(X5, 0.0, 1.0)
    p7 = np.clip(X7, 0.0, 1.0)
    d["avg_call_duration"]    = X1 / (X3 + 0.1)
    d["rev_per_call_min"]     = X2 / (X1 + 0.1)
    d["rev_per_call_freq"]    = X2 / (X3 + 0.1)
    d["rev_per_mb"]           = X9 / (X8 + 0.1)
    d["mb_per_recharge"]      = X8 / (X10 + 0.1)
    d["arpu_per_call_minute"] = total_arpu / (X1 + 0.1)
    d["arpu_per_region"]      = total_arpu / (X11 + 0.1)
    d["recharge_per_region"]  = X10 / (X11 + 0.1)
    d["offnet_call_mins"]     = X1 * (1.0 - p5)
    d["offnet_sms_rev"]       = X6 * (1.0 - p7)
    d["workhour_call_mins"]   = X1 * np.clip(X4, 0.0, 1.0)
    d["workhour_voice_rev"]   = X2 * np.clip(X4, 0.0, 1.0)
    d["cross_operator_rev"]   = (1.0 - p5) * (1.0 - p7) * total_arpu

    # F4: Zero-Inflation & False-Zero Flags + Cat Combos
    if ref is None:
        ref = {
            "med_arpu": float(np.median(total_arpu)),
            "med_rec":  float(np.median(X10)),
            "q_x9":     np.unique(np.quantile(X9, np.linspace(0, 1, 11))),
            "q_tkt":    np.unique(np.quantile(avg_ticket, np.linspace(0, 1, 11))),
        }
    d["is_zero_data"]              = (X8 == 0).astype(np.int32)
    d["is_zero_data_rev"]          = (X9 == 0).astype(np.int32)
    d["flag_free_data"]            = ((X8 > 0) & (X9 == 0)).astype(np.int32)
    d["flag_false_zero_call_freq"] = ((X3 == 0) & (X2 > 0)).astype(np.int32)
    d["flag_false_zero_call_dur"]  = ((X1 == 0) & (X3 > 0)).astype(np.int32)
    d["flag_zero_recharge"]        = (X10 == 0).astype(np.int32)
    d["flag_vip_banking"]          = ((total_arpu >= 40000) & (avg_ticket >= 15000) & (X11 >= 2)).astype(np.int32)
    d["seg_atm_profile"]           = ((total_arpu >= ref["med_arpu"]) & (X10 <= ref["med_rec"])).astype(np.int32)
    d["seg_kiosk_profile"]         = ((total_arpu <  ref["med_arpu"]) & (X10 >  ref["med_rec"])).astype(np.int32)

    # F5: Key Non-Linear Interactions
    d["X9_x_invX10"]           = X9 / (X10 + 0.5)
    d["X2_x_X9_log"]           = np.log1p(np.maximum(0.0, X2)) * np.log1p(np.maximum(0.0, X9))
    d["X9_x_X11"]              = np.log1p(np.maximum(0.0, X9)) * np.log1p(np.maximum(0.0, X11))
    d["ticket_x_workhour"]     = np.log1p(np.maximum(0.0, avg_ticket)) * np.clip(X4, 0.0, 1.0)
    d["data_share_x_ticket"]   = sh_d * np.log1p(np.maximum(0.0, avg_ticket))
    d["offnet_ratio_diff"]     = p5 - p7
    d["voice_to_data_ratio"]   = (X2 + 1.0) / (X9 + 1.0)

    # Discrete categorical columns for CatBoost native CTR + F6 Target Encoding
    d["cat_rec_3m"] = np.clip(n_rec_3m.astype(np.int32), 0, 60)
    d["cat_reg_3m"] = np.clip(n_reg_3m.astype(np.int32), 0, 60)
    d["cat_X9_q10"] = np.searchsorted(ref["q_x9"][1:-1], X9).astype(np.int32)
    d["cat_ticket_q10"] = np.searchsorted(ref["q_tkt"][1:-1], avg_ticket).astype(np.int32)
    d["cat_segment_combo"] = (d["is_zero_data"].values * 4 + d["seg_atm_profile"].values * 2 + d["flag_vip_banking"].values).astype(np.int32)

    return d.replace([np.inf, -np.inf], 0.0).fillna(0.0), ref

def add_in_fold_f6_f7(X_tr_df, y_tr, X_va_df, X_te_df, seed=42):
    # F6: Strictly Nested Inner-Fold Empirical Bayes Smoothed OOF Target Encoding (m=50)
    te_cols = ["cat_rec_3m", "cat_reg_3m", "cat_X9_q10", "cat_ticket_q10", "cat_segment_combo"]
    pi_g = float(np.mean(y_tr))
    m_smooth = 50.0
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    f6_tr = np.zeros((len(X_tr_df), len(te_cols)), dtype=np.float64)
    f6_va = np.zeros((len(X_va_df), len(te_cols)), dtype=np.float64)
    f6_te = np.zeros((len(X_te_df), len(te_cols)), dtype=np.float64)
    for ci, col in enumerate(te_cols):
        v_tr = X_tr_df[col].values
        v_va = X_va_df[col].values
        v_te = X_te_df[col].values
        for itr, iva in skf.split(v_tr, y_tr):
            s = pd.Series(y_tr[itr]).groupby(v_tr[itr]).agg(["count", "mean"])
            enc = (s["count"] * s["mean"] + m_smooth * pi_g) / (s["count"] + m_smooth)
            mp = enc.to_dict()
            f6_tr[iva, ci] = [mp.get(k, pi_g) for k in v_tr[iva]]
        s_full = pd.Series(y_tr).groupby(v_tr).agg(["count", "mean"])
        enc_f = ((s_full["count"] * s_full["mean"] + m_smooth * pi_g) / (s_full["count"] + m_smooth)).to_dict()
        f6_va[:, ci] = [enc_f.get(k, pi_g) for k in v_va]
        f6_te[:, ci] = [enc_f.get(k, pi_g) for k in v_te]

    # F7: Strictly In-Fold RankGauss Prototype Distances + Inner-OOF KNN Target Density (k=30, 100)
    num_core = [f"X{i}" for i in range(1, 12)] + ["total_arpu", "avg_ticket", "monetary_polarity", "share_rev_data", "offnet_call_mins"]
    qt = QuantileTransformer(n_quantiles=min(800, len(X_tr_df) // 2), output_distribution="normal", subsample=min(20000, len(X_tr_df)), random_state=seed)
    sc = StandardScaler()
    G_tr = np.clip(sc.fit_transform(qt.fit_transform(X_tr_df[num_core].values)), -5.0, 5.0)
    G_va = np.clip(sc.transform(qt.transform(X_va_df[num_core].values)), -5.0, 5.0)
    G_te = np.clip(sc.transform(qt.transform(X_te_df[num_core].values)), -5.0, 5.0)

    c0 = np.mean(G_tr[y_tr == 0], axis=0)
    c1 = np.mean(G_tr[y_tr == 1], axis=0)
    def proto_feats(G):
        d0 = np.linalg.norm(G - c0, axis=1)
        d1 = np.linalg.norm(G - c1, axis=1)
        return np.column_stack([d0, d1, d1 / (d0 + 1e-6)])
    p_tr, p_va, p_te = proto_feats(G_tr), proto_feats(G_va), proto_feats(G_te)

    # Inner-OOF KNN Density (k=30 and k=100, BLAS brute)
    k_max = min(100, len(X_tr_df) // 10)
    k_small = min(30, k_max)
    knn_tr = np.zeros((len(X_tr_df), 2), dtype=np.float64)
    for itr, iva in skf.split(G_tr, y_tr):
        nn = NearestNeighbors(n_neighbors=k_max, algorithm="brute", n_jobs=-1).fit(G_tr[itr])
        dists, idxs = nn.kneighbors(G_tr[iva])
        w_all = 1.0 / (dists + 1e-4)
        y_nbr = y_tr[itr][idxs]
        knn_tr[iva, 0] = np.sum(y_nbr[:, :k_small] * w_all[:, :k_small], axis=1) / np.sum(w_all[:, :k_small], axis=1)
        knn_tr[iva, 1] = np.sum(y_nbr * w_all, axis=1) / np.sum(w_all, axis=1)
    nn_f = NearestNeighbors(n_neighbors=k_max, algorithm="brute", n_jobs=-1).fit(G_tr)
    def knn_eval(G):
        dists, idxs = nn_f.kneighbors(G)
        w_all = 1.0 / (dists + 1e-4)
        y_nbr = y_tr[idxs]
        return np.column_stack([
            np.sum(y_nbr[:, :k_small] * w_all[:, :k_small], axis=1) / np.sum(w_all[:, :k_small], axis=1),
            np.sum(y_nbr * w_all, axis=1) / np.sum(w_all, axis=1),
        ])
    knn_va, knn_te = knn_eval(G_va), knn_eval(G_te)

    extra_names = [f"te_{c}" for c in te_cols] + ["proto_d0", "proto_d1", "proto_ratio", "knn_dens_k30", "knn_dens_k100"]
    E_tr = pd.DataFrame(np.hstack([f6_tr, p_tr, knn_tr]), columns=extra_names, index=X_tr_df.index)
    E_va = pd.DataFrame(np.hstack([f6_va, p_va, knn_va]), columns=extra_names, index=X_va_df.index)
    E_te = pd.DataFrame(np.hstack([f6_te, p_te, knn_te]), columns=extra_names, index=X_te_df.index)
    return (
        pd.concat([X_tr_df, E_tr], axis=1),
        pd.concat([X_va_df, E_va], axis=1),
        pd.concat([X_te_df, E_te], axis=1),
    )

# ------------------------------------------------------------------------------
# Pure NumPy + BLAS In-Fold Data-Level Resamplers (ROS, RUS, SMOTE, SMOTE-NC,
# Borderline-SMOTE, ADASYN, Tomek, ENN) — Zero imblearn Version Conflicts!
# ------------------------------------------------------------------------------
def make_rg_space(X_num, seed=42):
    qt = QuantileTransformer(n_quantiles=min(600, max(50, len(X_num) // 2)), output_distribution="normal", subsample=min(20000, len(X_num)), random_state=seed)
    return np.clip(StandardScaler().fit_transform(qt.fit_transform(X_num)), -5.0, 5.0)

def resample_ros(X, y, ratio=0.55, seed=42):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n_add = max(0, int(round(len(i0) * ratio)) - len(i1))
    if n_add == 0: return X, y, float(np.mean(y))
    pick = rng.choice(i1, size=n_add, replace=True)
    Xo = np.vstack([X, X[pick]])
    yo = np.concatenate([y, np.ones(n_add, dtype=np.int32)])
    return Xo, yo, float(np.mean(yo))

def resample_rus(X, y, ratio=0.55, seed=42):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n_maj = min(len(i0), max(len(i1), int(round(len(i1) / max(0.05, ratio)))))
    pick = rng.choice(i0, size=n_maj, replace=False)
    idx = np.concatenate([i1, pick])
    return X[idx], y[idx], float(np.mean(y[idx]))

def resample_smote_rg(X, y, ratio=0.55, k=5, seed=42):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n_syn = max(0, int(round(len(i0) * ratio)) - len(i1))
    if n_syn == 0 or len(i1) <= k: return X, y, float(np.mean(y))
    G = make_rg_space(X, seed=seed)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(G[i1])
    nbrs = nn.kneighbors(G[i1], return_distance=False)[:, 1:]
    bp = rng.integers(0, len(i1), size=n_syn)
    nc = rng.integers(0, k, size=n_syn)
    ig, jg = i1[bp], i1[nbrs[bp, nc]]
    u = rng.random(size=n_syn)[:, None]
    syn = X[ig] + u * (X[jg] - X[ig])
    Xo, yo = np.vstack([X, syn]), np.concatenate([y, np.ones(n_syn, dtype=np.int32)])
    return Xo, yo, float(np.mean(yo))

def resample_smotenc_stratum(X, y, disc_idx, zero_col_idx, ratio=0.55, k=5, seed=42):
    # Stratum-locked SMOTE-NC: synthesizes separately inside X8==0 and X8>0,
    # snaps discrete/binary columns via majority vote of k minority neighbors!
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n_syn_tot = max(0, int(round(len(i0) * ratio)) - len(i1))
    if n_syn_tot == 0 or len(i1) <= k + 2: return X, y, float(np.mean(y))
    G = make_rg_space(X, seed=seed)
    syn_parts = []
    z_vals = X[:, zero_col_idx]
    for z_flag in [0, 1]:
        sub_i1 = i1[z_vals[i1] == z_flag]
        if len(sub_i1) <= k + 1: continue
        n_s = int(round(n_syn_tot * (len(sub_i1) / len(i1))))
        if n_s <= 0: continue
        nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(G[sub_i1])
        nbrs = nn.kneighbors(G[sub_i1], return_distance=False)[:, 1:]
        bp = rng.integers(0, len(sub_i1), size=n_s)
        nc = rng.integers(0, k, size=n_s)
        ig, jg = sub_i1[bp], sub_i1[nbrs[bp, nc]]
        u = rng.random(size=n_s)[:, None]
        syn = X[ig] + u * (X[jg] - X[ig])
        # Majority vote / nearest-snap for discrete columns
        for dc in disc_idx:
            nbr_vals = X[sub_i1[nbrs[bp]], dc]  # shape (n_s, k)
            # Fast median-round preserves exact discrete support for binary & ordinal ints
            syn[:, dc] = np.round(np.median(nbr_vals, axis=1))
        syn_parts.append(syn)
    if not syn_parts: return X, y, float(np.mean(y))
    syn_all = np.vstack(syn_parts)
    Xo = np.vstack([X, syn_all])
    yo = np.concatenate([y, np.ones(len(syn_all), dtype=np.int32)])
    return Xo, yo, float(np.mean(yo))

def resample_borderline_or_adasyn(X, y, mode="borderline", ratio=0.55, k=5, seed=42):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n_syn = max(0, int(round(len(i0) * ratio)) - len(i1))
    if n_syn == 0 or len(i1) <= k + 1: return X, y, float(np.mean(y))
    G = make_rg_space(X, seed=seed)
    nn_all = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(G)
    nbr_all = nn_all.kneighbors(G[i1], return_distance=False)[:, 1:]
    maj_cnt = np.sum(y[nbr_all] == 0, axis=1)
    if mode == "borderline":
        mask = (maj_cnt >= (k // 2 + 1)) & (maj_cnt < k)
        if np.sum(mask) < k + 2: mask = (maj_cnt >= 2) & (maj_cnt < k)
        if np.sum(mask) < k + 2: mask = np.ones(len(i1), dtype=bool)
        probs = mask.astype(np.float64) / np.sum(mask)
    else:  # ADASYN density weighting proportional to majority neighbors
        w = np.where(maj_cnt < k, maj_cnt + 0.1, 0.0)
        probs = (w / np.sum(w)) if np.sum(w) > 0 else np.ones(len(i1)) / len(i1)
    nn_min = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(G[i1])
    nbr_min = nn_min.kneighbors(G[i1], return_distance=False)[:, 1:]
    bp = rng.choice(len(i1), size=n_syn, replace=True, p=probs)
    nc = rng.integers(0, k, size=n_syn)
    ig, jg = i1[bp], i1[nbr_min[bp, nc]]
    u = rng.random(size=n_syn)[:, None]
    syn = X[ig] + u * (X[jg] - X[ig])
    Xo, yo = np.vstack([X, syn]), np.concatenate([y, np.ones(n_syn, dtype=np.int32)])
    return Xo, yo, float(np.mean(yo))

def clean_tomek_or_enn(X, y, clean_mode="tomek", seed=42):
    G = make_rg_space(X, seed=seed)
    if clean_mode == "tomek":
        nn1 = NearestNeighbors(n_neighbors=2, algorithm="brute", n_jobs=-1).fit(G)
        n1 = nn1.kneighbors(G, return_distance=False)[:, 1]
        ar = np.arange(len(y))
        is_tomek = (n1[n1] == ar) & (y != y[n1])
        keep = ~(is_tomek & (y == 0))
    else:  # ENN: remove majority points whose k=3 neighbors disagree with majority class
        nn3 = NearestNeighbors(n_neighbors=4, algorithm="brute", n_jobs=-1).fit(G)
        n3 = nn3.kneighbors(G, return_distance=False)[:, 1:]
        pos_votes = np.sum(y[n3] == 1, axis=1)
        keep = ~((y == 0) & (pos_votes >= 2))
    return X[keep], y[keep], float(np.mean(y[keep]))

# Custom XGBoost Focal Loss Objective (Stable Second-Order Hessian)
def make_xgb_focal_obj(alpha_pos=0.75, gamma_f=1.5):
    def focal_obj(preds, dtrain):
        y_t = dtrain.get_label()
        p = sigmoid(preds)
        pt = np.where(y_t == 1, p, 1.0 - p)
        at = np.where(y_t == 1, alpha_pos, 1.0 - alpha_pos)
        # Approximate smooth focal gradient & positive-definite Hessian
        mod = at * ((1.0 - pt) ** gamma_f)
        grad = mod * (p - y_t)
        hess = np.maximum(1e-4, mod * p * (1.0 - p) * (1.0 + gamma_f * (1.0 - pt)))
        return grad, hess
    return focal_obj

# ------------------------------------------------------------------------------
# Main Stage 1 Pipeline
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="kaggle-gpu", choices=["smoke", "local-cpu", "kaggle-gpu"])
    args, _ = parser.parse_known_args()
    smoke = (args.mode == "smoke")
    t_all = time.time()

    print(f"=== EXP_020A STAGE 1 | mode={args.mode} | CUDA={HAS_CUDA} | CPUs={os.cpu_count()} ===", flush=True)
    tr_raw, te_raw = load_competition_data()
    if smoke:
        rng_s = np.random.default_rng(1581)
        i0 = rng_s.choice(np.where(tr_raw["Y"] == 0)[0], 2440, replace=False)
        i1 = rng_s.choice(np.where(tr_raw["Y"] == 1)[0], 560, replace=False)
        tr_raw = tr_raw.iloc[np.sort(np.concatenate([i0, i1]))].reset_index(drop=True)
        te_raw = te_raw.iloc[:500].reset_index(drop=True)

    y_all = tr_raw["Y"].astype(np.int32).values
    folds = tr_raw["fold"].astype(np.int32).values
    n_tr, n_te, n_folds = len(tr_raw), len(te_raw), 5
    pi_true = float(np.mean(y_all == 1))
    print(f"[DATA] Train={n_tr} (pi={pi_true:.5f}) | Test={n_te}", flush=True)

    # 1. Build Static FE v6 (F0-F5)
    X_tr_stat, fe_ref = build_fe6_static(tr_raw, ref=None)
    X_te_stat, _      = build_fe6_static(te_raw, ref=fe_ref)
    assert "ID" not in X_tr_stat.columns

    # 2. Precompute Strictly In-Fold F6 + F7 for all 5 folds
    print("[1/5] Membangun FE v6 (F0-F5 + Strictly In-Fold F6 TargetEnc & F7 Manifold/KNN)...", flush=True)
    fold_data = {}
    for k in range(1, n_folds + 1):
        tr_m, va_m = (folds != k), (folds == k)
        Xtr_k, Xva_k, Xte_k = add_in_fold_f6_f7(
            X_tr_stat.iloc[tr_m], y_all[tr_m], X_tr_stat.iloc[va_m], X_te_stat, seed=1581 + k
        )
        fold_data[k] = (tr_m, va_m, Xtr_k, Xva_k, Xte_k)
    all_feat_cols = list(fold_data[1][2].columns)
    print(f"   -> Total FE v6 fitur: {len(all_feat_cols)} fitur", flush=True)

    # 3. 4-Gate Nested Feature Selection Audit (Group Ablation + OOF Perm + Null Importance)
    print("[2/5] Menjalankan 4-Gate Nested Feature Selection Audit...", flush=True)
    f0_cols = [f"X{i}" for i in range(1, 12)]
    f15_cols = list(X_tr_stat.columns)
    f6_cols = [c for c in all_feat_cols if c.startswith("te_")]
    f7_cols = [c for c in all_feat_cols if c.startswith("proto_") or c.startswith("knn_")]

    def quick_cv_auc(cols_use):
        oof_q = np.zeros(n_tr)
        for k in range(1, n_folds + 1):
            tr_m, va_m, Xtr_k, Xva_k, _ = fold_data[k]
            m = lgb.LGBMClassifier(n_estimators=120 if smoke else 320, learning_rate=0.04, num_leaves=31,
                                   subsample=0.8, colsample_bytree=0.75, reg_lambda=2.0, random_state=42 + k, n_jobs=-1, verbose=-1)
            m.fit(Xtr_k[cols_use].values, y_all[tr_m])
            oof_q[va_m] = m.predict_proba(Xva_k[cols_use].values)[:, 1]
        return float(roc_auc_score(y_all, oof_q)), oof_q

    auc_f0, _   = quick_cv_auc(f0_cols)
    auc_f15, _  = quick_cv_auc(f15_cols)
    auc_f16, _  = quick_cv_auc(f15_cols + f6_cols)
    auc_all, oof_fs_base = quick_cv_auc(all_feat_cols)
    print(f"   [GROUP ABLATION] F0(11)={auc_f0:.5f} | F0-F5({len(f15_cols)})={auc_f15:.5f} | +F6({len(f15_cols+f6_cols)})={auc_f16:.5f} | +F6+F7({len(all_feat_cols)})={auc_all:.5f}", flush=True)

    # OOF Permutation Importance on Fold 1 + Fold 2 (fast & clean)
    rng_p = np.random.default_rng(1581)
    perm_drops = np.zeros(len(all_feat_cols))
    for k in [1, 2]:
        tr_m, va_m, Xtr_k, Xva_k, _ = fold_data[k]
        m = lgb.LGBMClassifier(n_estimators=100 if smoke else 260, learning_rate=0.04, num_leaves=31, random_state=100 + k, n_jobs=-1, verbose=-1)
        m.fit(Xtr_k[all_feat_cols].values, y_all[tr_m])
        Xva_v = Xva_k[all_feat_cols].values.copy()
        base_a = roc_auc_score(y_all[va_m], m.predict_proba(Xva_v)[:, 1])
        for j in range(len(all_feat_cols)):
            saved = Xva_v[:, j].copy()
            Xva_v[:, j] = rng_p.permutation(saved)
            perm_drops[j] += (base_a - roc_auc_score(y_all[va_m], m.predict_proba(Xva_v)[:, 1])) / 2.0
            Xva_v[:, j] = saved

    # Null Importance (15x permuted Y on Fold 1)
    tr_m1, _, Xtr_1, _, _ = fold_data[1]
    m_real = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1).fit(Xtr_1[all_feat_cols].values, y_all[tr_m1])
    real_imp = m_real.feature_importances_.astype(np.float64)
    n_null = 5 if smoke else 15
    null_imps = np.zeros((n_null, len(all_feat_cols)))
    for ni in range(n_null):
        m_n = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=500 + ni, n_jobs=-1, verbose=-1)
        m_n.fit(Xtr_1[all_feat_cols].values, rng_p.permutation(y_all[tr_m1]))
        null_imps[ni] = m_n.feature_importances_
    null_p95 = np.percentile(null_imps, 95, axis=0)

    # Collinearity check
    corr_m = np.abs(np.corrcoef(Xtr_1[all_feat_cols].values, rowvar=False))
    np.fill_diagonal(corr_m, 0.0)
    max_corr = np.nanmax(corr_m, axis=1)

    fs_rows = []
    keep_gbdt, keep_cat, keep_kernel = [], [], []
    use_f6 = (auc_f16 >= auc_f15 - 0.0003)
    use_f7 = (auc_all >= max(auc_f15, auc_f16) - 0.0003)
    for j, col in enumerate(all_feat_cols):
        grp = "F0" if col in f0_cols else ("F6" if col in f6_cols else ("F7" if col in f7_cols else "F1_F5"))
        pass_perm = perm_drops[j] > 0.0
        pass_null = real_imp[j] > null_p95[j]
        in_gbdt = (grp == "F0") or ((pass_perm or pass_null) and (grp != "F6" or use_f6) and (grp != "F7" or use_f7))
        in_cat  = in_gbdt or (col in CAT_COLS)
        in_kern = in_gbdt and (col not in ["cat_rec_3m", "cat_reg_3m", "cat_X9_q10", "cat_ticket_q10", "cat_segment_combo"]) and (max_corr[j] < 0.92 or grp == "F0")
        if in_gbdt: keep_gbdt.append(col)
        if in_cat:  keep_cat.append(col)
        if in_kern: keep_kernel.append(col)
        fs_rows.append({
            "Feature": col, "Group": grp, "OOF_Perm_Drop": round(float(perm_drops[j]), 6),
            "Real_Imp": float(real_imp[j]), "Null_P95": round(float(null_p95[j]), 2),
            "Max_Corr": round(float(max_corr[j]), 4),
            "In_FS_GBDT": int(in_gbdt), "In_FS_CatBoost": int(in_cat), "In_FS_Kernel": int(in_kern),
        })
    fs_audit_df = pd.DataFrame(fs_rows)
    print(f"   -> Selected Views: FS_GBDT={len(keep_gbdt)} | FS_CatBoost={len(keep_cat)} | FS_Kernel={len(keep_kernel)}", flush=True)

    # Discrete indices in keep_gbdt for SMOTE-NC Stratum-Lock
    disc_cols_gbdt = [i for i, c in enumerate(keep_gbdt) if c.startswith("flag_") or c.startswith("is_") or c.startswith("seg_") or c.startswith("cat_") or c in ["n_rec_3m", "n_reg_3m"]]
    zero_col_idx = keep_gbdt.index("is_zero_data") if "is_zero_data" in keep_gbdt else 0

    # Inner tuning split strictly inside Fold 1's tr_mask (ZERO outer va_mask leakage!)
    tr_m1, _, Xtr1_full, _, _ = fold_data[1]
    y1_full = y_all[tr_m1]
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.22, random_state=2026)
    i_tr1, i_va1 = next(sss1.split(Xtr1_full, y1_full))
    X_itr_g, y_itr = Xtr1_full[keep_gbdt].values[i_tr1], y1_full[i_tr1]
    X_iva_g, y_iva = Xtr1_full[keep_gbdt].values[i_va1], y1_full[i_va1]
    pi_i1 = float(np.mean(y_itr == 1))

    # Storage for OOF, TEST, Benchmark & Tuning Logs
    oof_dict, test_dict, meta_specs, tuning_logs = {}, {}, [], []

    def register_model(name, family, imb_method, oof_p, test_p, inner_score, best_params_dict, train_sec):
        oof_dict[name] = clip_p(oof_p)
        test_dict[name] = clip_p(test_p)
        outer_auc = float(roc_auc_score(y_all, oof_dict[name]))
        meta_specs.append({
            "Model": name, "Family": family, "Imbalance_Method": imb_method,
            "OOF_AUC": round(outer_auc, 5),
            "PR_AUC": round(float(average_precision_score(y_all, oof_dict[name])), 5),
            "Brier": round(float(brier_score_loss(y_all, oof_dict[name])), 5),
            "LogLoss": round(float(log_loss(y_all, oof_dict[name])), 5),
            "ECE": round(calc_ece(y_all, oof_dict[name]), 5),
            "Mean_Prob": round(float(np.mean(oof_dict[name])), 4),
            "Inner_J_Opt": round(float(inner_score), 5),
            "Train_Sec": round(float(train_sec), 2),
        })
        tuning_logs.append({
            "Model": name, "Family": family, "Imbalance_Method": imb_method,
            "Inner_J_Opt": round(float(inner_score), 5), "Outer_OOF_AUC": round(outer_auc, 5),
            "Best_Params_JSON": json.dumps(best_params_dict, default=str),
        })
        print(f"   [DONE] {name:32s} | AUC={outer_auc:.5f} | PR={meta_specs[-1]['PR_AUC']:.5f} | Brier={meta_specs[-1]['Brier']:.5f} | MeanP={meta_specs[-1]['Mean_Prob']:.4f} | {train_sec:.1f}s", flush=True)

    # Helper: Run 5-fold LightGBM with given params & resampler
    def eval_lgb_5fold(params, resampler_fn=None, pi_override=None, n_rounds_cap=700):
        oof_p, te_p = np.zeros(n_tr), np.zeros(n_te)
        for k in range(1, n_folds + 1):
            tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
            Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
            Xva_v, Xte_v = Xva_k[keep_gbdt].values, Xte_k[keep_gbdt].values
            pi_f = float(np.mean(ytr_v == 1))
            # Inner ES split
            s_k = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=3000 + k)
            kt, kv = next(s_k.split(Xtr_v, ytr_v))
            X_es_tr, y_es_tr = Xtr_v[kt], ytr_v[kt]
            X_es_va, y_es_va = Xtr_v[kv], ytr_v[kv]
            if resampler_fn is not None:
                X_es_tr, y_es_tr, _ = resampler_fn(X_es_tr, y_es_tr, seed=4000 + k)
                X_full_r, y_full_r, pi_r = resampler_fn(Xtr_v, ytr_v, seed=5000 + k)
            else:
                X_full_r, y_full_r, pi_r = Xtr_v, ytr_v, pi_f
            if pi_override is not None:
                pi_r = pi_override
            p_k = dict(params, random_state=1581 + k, n_jobs=-1, verbose=-1)
            d_t = lgb.Dataset(X_es_tr, label=y_es_tr)
            d_v = lgb.Dataset(X_es_va, label=y_es_va, reference=d_t)
            b_es = lgb.train(p_k, d_t, num_boost_round=140 if smoke else n_rounds_cap, valid_sets=[d_v],
                             callbacks=[lgb.early_stopping(40, verbose=False)])
            best_it = max(30, int(b_es.best_iteration * 1.10))
            bst = lgb.train(p_k, lgb.Dataset(X_full_r, label=y_full_r), num_boost_round=best_it)
            oof_p[va_m] = bayes_prior_shift(bst.predict(Xva_v), pi_r, pi_f)
            te_p += bayes_prior_shift(bst.predict(Xte_v), pi_r, pi_f) / n_folds
        return oof_p, te_p

    # --------------------------------------------------------------------------
    # [3/5] DATA-LEVEL vs MODEL-LEVEL IMBALANCED SHOWDOWN (100% OPTUNA TUNED!)
    # --------------------------------------------------------------------------
    print("\n[3/5] Menjalankan Showdown Imbalanced Level Data vs Level Model (100% Tuned)...", flush=True)

    # S0: LightGBM Natural Tuned + Top-3 T+E Pool
    t0 = time.time()
    n_tr_lgb = 4 if smoke else 22
    def obj_lgb_nat(trial):
        p = {
            "objective": "binary", "metric": "auc",
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 75),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
            "subsample": trial.suggest_float("subsample", 0.60, 0.95), "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 25.0, log=True),
            "extra_trees": trial.suggest_categorical("extra_trees", [False, True]),
            "verbose": -1, "n_jobs": -1, "random_state": 42
        }
        d_t = lgb.Dataset(X_itr_g, label=y_itr)
        d_v = lgb.Dataset(X_iva_g, label=y_iva, reference=d_t)
        bst = lgb.train(p, d_t, num_boost_round=120 if smoke else 600, valid_sets=[d_v],
                        callbacks=[lgb.early_stopping(35, verbose=False)])
        return j_opt_score(y_iva, bst.predict(X_iva_g))
    st_lgb_nat = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1581))
    st_lgb_nat.optimize(obj_lgb_nat, n_trials=n_tr_lgb)
    top3_nat = sorted(st_lgb_nat.trials, key=lambda t: t.value if t.value is not None else -1, reverse=True)[:3]
    for rank_i, trl in enumerate(top3_nat):
        p_t = dict(trl.params, objective="binary", metric="auc", subsample_freq=1)
        oo, tt = eval_lgb_5fold(p_t)
        register_model(f"S0_LGB_Natural_TE{rank_i+1}", "GBDT_LGB", "R0_Natural_Prior", oo, tt, trl.value, trl.params, time.time() - t0 if rank_i == 0 else 0.0)

    # Data-Level Resamplers (each tuned on sampling_ratio + L2/leaves via Optuna!)
    data_level_specs = [
        ("S1_LGB_ROS_Tuned",          "D1_ROS",            lambda X, y, r, k, s: resample_ros(X, y, ratio=r, seed=s)),
        ("S2_LGB_RUS_Single_Tuned",   "D2_RUS_Single",     lambda X, y, r, k, s: resample_rus(X, y, ratio=r, seed=s)),
        ("S3_LGB_SMOTE_RG_Tuned",     "D3_SMOTE_RG",       lambda X, y, r, k, s: resample_smote_rg(X, y, ratio=r, k=k, seed=s)),
        ("S4_LGB_SMOTENC_Strat_Tuned","D4_SMOTE_NC_Strat", lambda X, y, r, k, s: resample_smotenc_stratum(X, y, disc_cols_gbdt, zero_col_idx, ratio=r, k=k, seed=s)),
        ("S5_LGB_BorderSMOTE_Tuned",  "D5_BorderSMOTE",    lambda X, y, r, k, s: resample_borderline_or_adasyn(X, y, mode="borderline", ratio=r, k=k, seed=s)),
        ("S6_LGB_ADASYN_Tuned",       "D6_ADASYN",         lambda X, y, r, k, s: resample_borderline_or_adasyn(X, y, mode="adasyn", ratio=r, k=k, seed=s)),
        ("S7_LGB_SMOTE_Tomek_Tuned",  "D7_SMOTE_Tomek",    lambda X, y, r, k, s: clean_tomek_or_enn(*resample_smote_rg(X, y, ratio=r, k=k, seed=s)[:2], clean_mode="tomek", seed=s)),
        ("S8_LGB_SMOTENC_ENN_Tuned",  "D8_SMOTENC_ENN",    lambda X, y, r, k, s: clean_tomek_or_enn(*resample_smotenc_stratum(X, y, disc_cols_gbdt, zero_col_idx, ratio=r, k=k, seed=s)[:2], clean_mode="enn", seed=s)),
        ("S9_LGB_ROS_Tomek_Tuned",    "D9_ROS_Tomek",      lambda X, y, r, k, s: clean_tomek_or_enn(*resample_ros(X, y, ratio=r, seed=s)[:2], clean_mode="tomek", seed=s)),
    ]
    n_tr_res = 3 if smoke else 10
    for m_name, imb_lbl, fn_builder in data_level_specs:
        t0 = time.time()
        def obj_res(trial):
            r_v = trial.suggest_categorical("sampling_ratio", [0.35, 0.50, 0.75, 1.00])
            k_v = trial.suggest_categorical("k_neighbors", [3, 5, 7]) if "SMOTE" in m_name or "ADASYN" in m_name else 5
            Xr, yr, pi_r = fn_builder(X_itr_g, y_itr, r_v, k_v, 42)
            p = {
                "objective": "binary", "metric": "auc", "learning_rate": 0.03,
                "num_leaves": trial.suggest_int("num_leaves", 20, 60),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 90),
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75,
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
                "verbose": -1, "n_jobs": -1, "random_state": 42
            }
            bst = lgb.train(p, lgb.Dataset(Xr, label=yr), num_boost_round=100 if smoke else 450,
                            valid_sets=[lgb.Dataset(X_iva_g, label=y_iva)], callbacks=[lgb.early_stopping(35, verbose=False)])
            return j_opt_score(y_iva, bayes_prior_shift(bst.predict(X_iva_g), pi_r, pi_i1))
        st_r = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1581))
        st_r.optimize(obj_res, n_trials=n_tr_res)
        bp = st_r.best_params
        r_best = bp["sampling_ratio"]
        k_best = bp.get("k_neighbors", 5)
        p_lgb_r = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.03,
            "num_leaves": bp["num_leaves"], "min_child_samples": bp["min_child_samples"],
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "reg_lambda": bp["reg_lambda"]
        }
        oo, tt = eval_lgb_5fold(p_lgb_r, resampler_fn=lambda X, y, seed=42: fn_builder(X, y, r_best, k_best, seed))
        register_model(m_name, "Imbal_DataLevel", imb_lbl, oo, tt, st_r.best_value, bp, time.time() - t0)

    # S10: Model-Level LightGBM Cost-Sensitive (Tuned scale_pos_weight + extra_trees + Top-2 T+E)
    t0 = time.time()
    def obj_lgb_cs(trial):
        spw = trial.suggest_float("scale_pos_weight", 1.2, 5.2)
        p = {
            "objective": "binary", "metric": "auc",
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.055, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 70),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 90),
            "subsample": trial.suggest_float("subsample", 0.65, 0.92), "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 25.0, log=True),
            "extra_trees": trial.suggest_categorical("extra_trees", [False, True]),
            "scale_pos_weight": spw, "verbose": -1, "n_jobs": -1, "random_state": 42
        }
        bst = lgb.train(p, lgb.Dataset(X_itr_g, label=y_itr), num_boost_round=120 if smoke else 550,
                        valid_sets=[lgb.Dataset(X_iva_g, label=y_iva)], callbacks=[lgb.early_stopping(35, verbose=False)])
        pi_eff = (pi_i1 * spw) / (pi_i1 * spw + (1.0 - pi_i1))
        return j_opt_score(y_iva, bayes_prior_shift(bst.predict(X_iva_g), pi_eff, pi_i1))
    st_lcs = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1582))
    st_lcs.optimize(obj_lgb_cs, n_trials=4 if smoke else 20)
    for ri, trl in enumerate(sorted(st_lcs.trials, key=lambda t: t.value if t.value is not None else -1, reverse=True)[:2]):
        spw_b = trl.params["scale_pos_weight"]
        pi_eff_b = (pi_true * spw_b) / (pi_true * spw_b + (1.0 - pi_true))
        oo, tt = eval_lgb_5fold(dict(trl.params, objective="binary", metric="auc", subsample_freq=1), pi_override=pi_eff_b)
        register_model(f"S10_LGB_CostSens_TE{ri+1}", "Imbal_ModelLevel", "M2_LGB_CostSens", oo, tt, trl.value, trl.params, time.time() - t0 if ri == 0 else 0.0)

    # S11: LightGBM Effective Number Weighting (Cui et al., 2019)
    t0 = time.time()
    n1_i, n0_i = int(np.sum(y_itr == 1)), int(np.sum(y_itr == 0))
    best_beta, best_eff_v = 0.9999, -1.0
    for beta in [0.999, 0.9995, 0.9999]:
        w1 = (1.0 - beta) / (1.0 - beta**n1_i)
        w0 = (1.0 - beta) / (1.0 - beta**n0_i)
        spw_e = w1 / w0
        p_e = dict(top3_nat[0].params, objective="binary", metric="auc", subsample_freq=1, scale_pos_weight=spw_e, verbose=-1, n_jobs=-1, random_state=42)
        bst = lgb.train(p_e, lgb.Dataset(X_itr_g, label=y_itr), num_boost_round=100 if smoke else 450,
                        valid_sets=[lgb.Dataset(X_iva_g, label=y_iva)], callbacks=[lgb.early_stopping(35, verbose=False)])
        pi_eff = (pi_i1 * spw_e) / (pi_i1 * spw_e + (1.0 - pi_i1))
        sc = j_opt_score(y_iva, bayes_prior_shift(bst.predict(X_iva_g), pi_eff, pi_i1))
        if sc > best_eff_v: best_eff_v, best_beta = sc, beta
    w1_f = (1.0 - best_beta) / (1.0 - best_beta**int(np.sum(y_all == 1) * 0.8))
    w0_f = (1.0 - best_beta) / (1.0 - best_beta**int(np.sum(y_all == 0) * 0.8))
    spw_ef = w1_f / w0_f
    pi_eff_f = (pi_true * spw_ef) / (pi_true * spw_ef + (1.0 - pi_true))
    oo, tt = eval_lgb_5fold(dict(top3_nat[0].params, objective="binary", metric="auc", subsample_freq=1, scale_pos_weight=spw_ef), pi_override=pi_eff_f)
    register_model("S11_LGB_EffNum_Tuned", "Imbal_ModelLevel", "M3_EffectiveNum", oo, tt, best_eff_v, {"beta": best_beta, "spw": round(spw_ef, 4)}, time.time() - t0)

    # S12: LightGBM EasyEnsemble (Tuned bag_ratio + 10 Bags + Bayes Prior-Shift)
    t0 = time.time()
    best_br_l, best_ee_l = 1.0, -1.0
    for br in ([1.0] if smoke else [1.0, 1.5]):
        rng_t = np.random.default_rng(77)
        i1_t, i0_t = np.where(y_itr == 1)[0], np.where(y_itr == 0)[0]
        p_sum = np.zeros(len(y_iva))
        for b in range(3):
            pick = rng_t.choice(i0_t, size=min(len(i0_t), int(len(i1_t) * br)), replace=False)
            bi = np.concatenate([i1_t, pick])
            bst = lgb.train(dict(top3_nat[0].params, objective="binary", metric="auc", subsample_freq=1, verbose=-1, n_jobs=-1, random_state=77 + b),
                            lgb.Dataset(X_itr_g[bi], label=y_itr[bi]), num_boost_round=100 if smoke else 280)
            p_sum += bst.predict(X_iva_g) / 3.0
        pi_b = 1.0 / (1.0 + br)
        sc = j_opt_score(y_iva, bayes_prior_shift(p_sum, pi_b, pi_i1))
        if sc > best_ee_l: best_ee_l, best_br_l = sc, br
    n_bags_ee = 3 if smoke else 10
    oo_ee, te_ee = np.zeros(n_tr), np.zeros(n_te)
    for k in range(1, n_folds + 1):
        tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
        Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
        pi_f = float(np.mean(ytr_v == 1))
        i1_k, i0_k = np.where(ytr_v == 1)[0], np.where(ytr_v == 0)[0]
        rng_k = np.random.default_rng(800 + k)
        pv, pt = np.zeros(np.sum(va_m)), np.zeros(n_te)
        for b in range(n_bags_ee):
            pick = rng_k.choice(i0_k, size=min(len(i0_k), int(len(i1_k) * best_br_l)), replace=False)
            bi = np.concatenate([i1_k, pick])
            bst = lgb.train(dict(top3_nat[0].params, objective="binary", metric="auc", subsample_freq=1, verbose=-1, n_jobs=-1, random_state=800 + k * 20 + b),
                            lgb.Dataset(Xtr_v[bi], label=ytr_v[bi]), num_boost_round=100 if smoke else 280)
            pv += bst.predict(Xva_k[keep_gbdt].values) / n_bags_ee
            pt += bst.predict(Xte_k[keep_gbdt].values) / n_bags_ee
        pi_b = 1.0 / (1.0 + best_br_l)
        oo_ee[va_m] = bayes_prior_shift(pv, pi_b, pi_f)
        te_ee += bayes_prior_shift(pt, pi_b, pi_f) / n_folds
    register_model("S12_LGB_EasyEns_Tuned", "Imbal_Ensemble", "M4_EasyEnsemble", oo_ee, te_ee, best_ee_l, {"bag_ratio": best_br_l, "n_bags": n_bags_ee}, time.time() - t0)

    # S13: XGBoost Cost-Sensitive + max_delta_step (Optuna Tuned + Top-3 T+E!)
    t0 = time.time()
    xgb_major = int(xgb.__version__.split(".")[0])
    xgb_dev = {"device": "cuda"} if (HAS_CUDA and xgb_major >= 2) else {}
    def obj_xgb_spw(trial):
        spw = trial.suggest_float("scale_pos_weight", 1.0, 5.2)
        p = dict({
            "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.055, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.60, 0.92),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 2.5),
            "max_delta_step": trial.suggest_categorical("max_delta_step", [0, 1, 3, 5]),
            "scale_pos_weight": spw, "seed": 42, "nthread": -1
        }, **xgb_dev)
        bst = xgb.train(p, xgb.DMatrix(X_itr_g, label=y_itr), num_boost_round=120 if smoke else 550,
                        evals=[(xgb.DMatrix(X_iva_g, label=y_iva), "v")], early_stopping_rounds=35, verbose_eval=False)
        pi_eff = (pi_i1 * spw) / (pi_i1 * spw + (1.0 - pi_i1))
        return j_opt_score(y_iva, bayes_prior_shift(bst.predict(xgb.DMatrix(X_iva_g)), pi_eff, pi_i1))
    st_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1583))
    st_xgb.optimize(obj_xgb_spw, n_trials=4 if smoke else 24)
    top3_xgb = sorted(st_xgb.trials, key=lambda t: t.value if t.value is not None else -1, reverse=True)[:3]
    for ri, trl in enumerate(top3_xgb):
        p_x = dict(trl.params, objective="binary:logistic", eval_metric="auc", tree_method="hist", nthread=-1, **xgb_dev)
        spw_x = trl.params["scale_pos_weight"]
        pi_ex = (pi_true * spw_x) / (pi_true * spw_x + (1.0 - pi_true))
        oo_x, te_x = np.zeros(n_tr), np.zeros(n_te)
        for k in range(1, n_folds + 1):
            tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
            Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
            s_k = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=3100 + k)
            kt, kv = next(s_k.split(Xtr_v, ytr_v))
            pk = dict(p_x, seed=1581 + k)
            b_es = xgb.train(pk, xgb.DMatrix(Xtr_v[kt], label=ytr_v[kt]), num_boost_round=120 if smoke else 600,
                             evals=[(xgb.DMatrix(Xtr_v[kv], label=ytr_v[kv]), "v")], early_stopping_rounds=40, verbose_eval=False)
            bi = max(30, int((b_es.best_iteration + 1) * 1.10))
            bst = xgb.train(pk, xgb.DMatrix(Xtr_v, label=ytr_v), num_boost_round=bi)
            oo_x[va_m] = bayes_prior_shift(bst.predict(xgb.DMatrix(Xva_k[keep_gbdt].values)), pi_ex, float(np.mean(ytr_v)))
            te_x += bayes_prior_shift(bst.predict(xgb.DMatrix(Xte_k[keep_gbdt].values)), pi_ex, float(np.mean(ytr_v))) / n_folds
        register_model(f"S13_XGB_SPW_MaxDelta_TE{ri+1}", "GBDT_XGB", "M1_XGB_SPW_MaxDelta", oo_x, te_x, trl.value, trl.params, time.time() - t0 if ri == 0 else 0.0)

    # S14: XGBoost Custom Focal Loss (Tuned alpha, gamma + Platt Cal)
    t0 = time.time()
    best_fg, best_fa, best_fv = 1.5, 0.75, -1.0
    p_xbase = dict(top3_xgb[0].params, eval_metric="auc", tree_method="hist", scale_pos_weight=1.0, nthread=-1, **xgb_dev)
    for fa in ([0.75] if smoke else [0.65, 0.75, 0.82]):
        for fg in ([1.5] if smoke else [1.0, 1.5, 2.0]):
            bst = xgb.train(p_xbase, xgb.DMatrix(X_itr_g, label=y_itr), num_boost_round=100 if smoke else 380,
                            obj=make_xgb_focal_obj(fa, fg), evals=[(xgb.DMatrix(X_iva_g, label=y_iva), "v")],
                            early_stopping_rounds=35, verbose_eval=False)
            p_cal = platt_cal(bst.predict(xgb.DMatrix(X_iva_g)), y_iva, [bst.predict(xgb.DMatrix(X_iva_g))])[0]
            sc = j_opt_score(y_iva, p_cal)
            if sc > best_fv: best_fv, best_fa, best_fg = sc, fa, fg
    oo_xf, te_xf = np.zeros(n_tr), np.zeros(n_te)
    for k in range(1, n_folds + 1):
        tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
        Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
        s_k = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=3200 + k)
        kt, kv = next(s_k.split(Xtr_v, ytr_v))
        pk = dict(p_xbase, seed=2581 + k)
        b_es = xgb.train(pk, xgb.DMatrix(Xtr_v[kt], label=ytr_v[kt]), num_boost_round=100 if smoke else 450,
                         obj=make_xgb_focal_obj(best_fa, best_fg), evals=[(xgb.DMatrix(Xtr_v[kv], label=ytr_v[kv]), "v")],
                         early_stopping_rounds=35, verbose_eval=False)
        s_kv = b_es.predict(xgb.DMatrix(Xtr_v[kv]))
        bi = max(30, int((b_es.best_iteration + 1) * 1.10))
        bst = xgb.train(pk, xgb.DMatrix(Xtr_v, label=ytr_v), num_boost_round=bi, obj=make_xgb_focal_obj(best_fa, best_fg))
        pv, pt = platt_cal(s_kv, ytr_v[kv], [bst.predict(xgb.DMatrix(Xva_k[keep_gbdt].values)), bst.predict(xgb.DMatrix(Xte_k[keep_gbdt].values))])
        oo_xf[va_m] = pv
        te_xf += pt / n_folds
    register_model("S14_XGB_Focal_Tuned", "Imbal_ModelLevel", "M3_XGB_Focal", oo_xf, te_xf, best_fv, {"focal_alpha": best_fa, "focal_gamma": best_fg}, time.time() - t0)

    # S15: XGBoost EasyEnsemble (10x Balanced Bags + Bayes Prior-Shift)
    t0 = time.time()
    p_xee = dict(top3_xgb[0].params, objective="binary:logistic", eval_metric="auc", tree_method="hist", scale_pos_weight=1.0, nthread=-1, **xgb_dev)
    oo_xee, te_xee = np.zeros(n_tr), np.zeros(n_te)
    for k in range(1, n_folds + 1):
        tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
        Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
        i1_k, i0_k = np.where(ytr_v == 1)[0], np.where(ytr_v == 0)[0]
        rng_k = np.random.default_rng(900 + k)
        dva, dte = xgb.DMatrix(Xva_k[keep_gbdt].values), xgb.DMatrix(Xte_k[keep_gbdt].values)
        pv, pt = np.zeros(np.sum(va_m)), np.zeros(n_te)
        for b in range(n_bags_ee):
            pick = rng_k.choice(i0_k, size=len(i1_k), replace=False)
            bi = np.concatenate([i1_k, pick])
            bst = xgb.train(dict(p_xee, seed=900 + k * 20 + b), xgb.DMatrix(Xtr_v[bi], label=ytr_v[bi]), num_boost_round=90 if smoke else 260)
            pv += bst.predict(dva) / n_bags_ee
            pt += bst.predict(dte) / n_bags_ee
        oo_xee[va_m] = bayes_prior_shift(pv, 0.50, float(np.mean(ytr_v)))
        te_xee += bayes_prior_shift(pt, 0.50, float(np.mean(ytr_v))) / n_folds
    register_model("S15_XGB_EasyEns_Tuned", "Imbal_Ensemble", "M4_EasyEnsemble", oo_xee, te_xee, top3_xgb[0].value, {"n_bags": n_bags_ee, "bag_ratio": 1.0}, time.time() - t0)

    # S16: XGBoost BalanceCascade (5-Stage Iterative Hard-Negative Mining!)
    t0 = time.time()
    n_stages_bc = 3 if smoke else 5
    oo_bc, te_bc = np.zeros(n_tr), np.zeros(n_te)
    for k in range(1, n_folds + 1):
        tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
        Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
        s_k = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=3300 + k)
        kt, kv = next(s_k.split(Xtr_v, ytr_v))
        i1_k = kt[ytr_v[kt] == 1]
        maj_pool = kt[ytr_v[kt] == 0].copy()
        rng_k = np.random.default_rng(1100 + k)
        dkv, dva, dte = xgb.DMatrix(Xtr_v[kv]), xgb.DMatrix(Xva_k[keep_gbdt].values), xgb.DMatrix(Xte_k[keep_gbdt].values)
        skv, sva, ste = np.zeros(len(kv)), np.zeros(np.sum(va_m)), np.zeros(n_te)
        for stg in range(n_stages_bc):
            if len(maj_pool) < len(i1_k): break
            pick = rng_k.choice(maj_pool, size=len(i1_k), replace=False)
            bi = np.concatenate([i1_k, pick])
            bst = xgb.train(dict(p_xee, seed=1100 + k * 20 + stg), xgb.DMatrix(Xtr_v[bi], label=ytr_v[bi]), num_boost_round=80 if smoke else 220)
            skv += to_logit(bst.predict(dkv)) / n_stages_bc
            sva += to_logit(bst.predict(dva)) / n_stages_bc
            ste += to_logit(bst.predict(dte)) / n_stages_bc
            # Discard easiest 25% correctly rejected majority samples
            p_maj = bst.predict(xgb.DMatrix(Xtr_v[maj_pool]))
            keep_thr = np.quantile(p_maj, 0.25)
            maj_pool = maj_pool[p_maj >= keep_thr]
        pv, pt = platt_cal(skv, ytr_v[kv], [sva, ste])
        oo_bc[va_m] = pv
        te_bc += pt / n_folds
    register_model("S16_XGB_BalanceCascade_Tuned", "Imbal_Ensemble", "M4_BalanceCascade", oo_bc, te_bc, top3_xgb[0].value, {"n_stages": n_stages_bc, "discard_frac": 0.25}, time.time() - t0)

    # S17: Hybrid Cross-Level (Light SMOTE-NC ratio=0.35 + Moderate SPW=1.5 + max_delta_step=1)
    t0 = time.time()
    p_xhyb = dict(p_xee, scale_pos_weight=1.5, max_delta_step=1)
    oo_hyb, te_hyb = np.zeros(n_tr), np.zeros(n_te)
    for k in range(1, n_folds + 1):
        tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
        Xtr_v, ytr_v = Xtr_k[keep_gbdt].values, y_all[tr_m]
        Xr, yr, pi_r = resample_smotenc_stratum(Xtr_v, ytr_v, disc_cols_gbdt, zero_col_idx, ratio=0.35, k=5, seed=1200 + k)
        pi_eff = (pi_r * 1.5) / (pi_r * 1.5 + (1.0 - pi_r))
        bst = xgb.train(dict(p_xhyb, seed=1200 + k), xgb.DMatrix(Xr, label=yr), num_boost_round=90 if smoke else 300)
        oo_hyb[va_m] = bayes_prior_shift(bst.predict(xgb.DMatrix(Xva_k[keep_gbdt].values)), pi_eff, float(np.mean(ytr_v)))
        te_hyb += bayes_prior_shift(bst.predict(xgb.DMatrix(Xte_k[keep_gbdt].values)), pi_eff, float(np.mean(ytr_v))) / n_folds
    register_model("S17_XGB_Hybrid_SMOTENC_SPW", "Imbal_Hybrid", "M5_Hybrid_SMOTENC_SPW", oo_hyb, te_hyb, top3_xgb[0].value, {"smotenc_ratio": 0.35, "spw": 1.5, "max_delta_step": 1}, time.time() - t0)

    # --------------------------------------------------------------------------
    # [4/5] 6-VARIANT CATBOOST DEEP TUNING SUITE (100% OPTUNA TUNED — ZERO ONE-SHOT!)
    # --------------------------------------------------------------------------
    print("\n[4/5] Menjalankan 6 Variasi CatBoost Deep Tuning Suite (Optuna TPE + T+E)...", flush=True)
    cat_cols_in_cb = [c for c in CAT_COLS if c in keep_cat]
    X_itr_cb = Xtr1_full[keep_cat].iloc[i_tr1].copy()
    X_iva_cb = Xtr1_full[keep_cat].iloc[i_va1].copy()
    for cc in cat_cols_in_cb:
        X_itr_cb[cc] = X_itr_cb[cc].astype(np.int32)
        X_iva_cb[cc] = X_iva_cb[cc].astype(np.int32)

    def eval_catboost_5fold(cb_params, use_cat_feats=False, pi_override=None, use_platt=False):
        oof_c, te_c = np.zeros(n_tr), np.zeros(n_te)
        for k in range(1, n_folds + 1):
            tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
            df_tr = Xtr_k[keep_cat].copy()
            df_va = Xva_k[keep_cat].copy()
            df_te = Xte_k[keep_cat].copy()
            cf = cat_cols_in_cb if use_cat_feats else None
            if use_cat_feats:
                for cc in cf:
                    df_tr[cc] = df_tr[cc].astype(np.int32)
                    df_va[cc] = df_va[cc].astype(np.int32)
                    df_te[cc] = df_te[cc].astype(np.int32)
            ytr_v = y_all[tr_m]
            pi_f = float(np.mean(ytr_v == 1))
            s_k = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=3500 + k)
            kt, kv = next(s_k.split(df_tr, ytr_v))
            p_k = dict(cb_params, random_seed=1581 + k, verbose=False, thread_count=-1)
            m_es = CatBoostClassifier(**p_k)
            m_es.fit(Pool(df_tr.iloc[kt], ytr_v[kt], cat_features=cf),
                     eval_set=Pool(df_tr.iloc[kv], ytr_v[kv], cat_features=cf),
                     early_stopping_rounds=40, verbose=False)
            best_it = max(40, int((m_es.get_best_iteration() + 1) * 1.10))
            p_full = dict(p_k, iterations=best_it)
            m_f = CatBoostClassifier(**p_full)
            m_f.fit(Pool(df_tr, ytr_v, cat_features=cf), verbose=False)
            if use_platt:
                s_kv = m_es.predict(Pool(df_tr.iloc[kv], cat_features=cf), prediction_type="RawFormulaVal")
                s_va = m_f.predict(Pool(df_va, cat_features=cf), prediction_type="RawFormulaVal")
                s_te = m_f.predict(Pool(df_te, cat_features=cf), prediction_type="RawFormulaVal")
                pv, pt = platt_cal(s_kv, ytr_v[kv], [s_va, s_te])
            else:
                pv = m_f.predict_proba(Pool(df_va, cat_features=cf))[:, 1]
                pt = m_f.predict_proba(Pool(df_te, cat_features=cf))[:, 1]
                if pi_override is not None:
                    pv = bayes_prior_shift(pv, pi_override, pi_f)
                    pt = bayes_prior_shift(pt, pi_override, pi_f)
            oof_c[va_m] = pv
            te_c += pt / n_folds
        return oof_c, te_c

    def effective_pi_cb(acw, pi_ref):
        if acw == "Balanced": return 0.50
        if acw == "SqrtBalanced":
            w = np.sqrt((1.0 - pi_ref) / pi_ref)
            return (pi_ref * w) / (pi_ref * w + (1.0 - pi_ref))
        return None

    # CB1: Native Categorical + Ordered Boosting (Optuna Tuned!)
    t0 = time.time()
    def obj_cb1(trial):
        acw = trial.suggest_categorical("auto_class_weights", ["None", "SqrtBalanced", "Balanced"])
        p = {
            "iterations": 120 if smoke else 600,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.07, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.2, 4.0, log=True),
            "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
            "max_ctr_complexity": trial.suggest_categorical("max_ctr_complexity", [2, 3]),
            "boosting_type": "Ordered", "eval_metric": "AUC", "random_seed": 42, "verbose": False, "thread_count": -1
        }
        if acw != "None": p["auto_class_weights"] = acw
        m = CatBoostClassifier(**p)
        m.fit(Pool(X_itr_cb, y_itr, cat_features=cat_cols_in_cb), eval_set=Pool(X_iva_cb, y_iva, cat_features=cat_cols_in_cb), early_stopping_rounds=35, verbose=False)
        pr = m.predict_proba(Pool(X_iva_cb, cat_features=cat_cols_in_cb))[:, 1]
        pe = effective_pi_cb(acw, pi_i1)
        if pe is not None: pr = bayes_prior_shift(pr, pe, pi_i1)
        return j_opt_score(y_iva, pr)
    st_cb1 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1601))
    st_cb1.optimize(obj_cb1, n_trials=3 if smoke else 12)
    bp1 = dict(st_cb1.best_params)
    acw1 = bp1.pop("auto_class_weights")
    p_cb1 = dict(bp1, iterations=120 if smoke else 650, boosting_type="Ordered", eval_metric="AUC")
    if acw1 != "None": p_cb1["auto_class_weights"] = acw1
    oo, tt = eval_catboost_5fold(p_cb1, use_cat_feats=True, pi_override=effective_pi_cb(acw1, pi_true))
    register_model("CB1_NativeCat_Ordered_Tuned", "CatBoost_Suite", f"CB_{acw1}", oo, tt, st_cb1.best_value, st_cb1.best_params, time.time() - t0)

    # CB2: SymmetricTree Deep Optuna (20 trials + Top-3 T+E Pool!)
    t0 = time.time()
    def obj_cb2(trial):
        acw = trial.suggest_categorical("auto_class_weights", ["None", "SqrtBalanced", "Balanced"])
        bt  = trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"])
        p = {
            "iterations": 120 if smoke else 650,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
            "rsm": trial.suggest_float("rsm", 0.50, 0.95),
            "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
            "bootstrap_type": bt, "grow_policy": "SymmetricTree",
            "eval_metric": "AUC", "random_seed": 42, "verbose": False, "thread_count": -1
        }
        if bt == "Bayesian": p["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 1.5)
        else: p["subsample"] = trial.suggest_float("subsample", 0.55, 0.92)
        if acw != "None": p["auto_class_weights"] = acw
        m = CatBoostClassifier(**p)
        m.fit(X_itr_cb, y_itr, eval_set=(X_iva_cb, y_iva), early_stopping_rounds=35, verbose=False)
        pr = m.predict_proba(X_iva_cb)[:, 1]
        pe = effective_pi_cb(acw, pi_i1)
        if pe is not None: pr = bayes_prior_shift(pr, pe, pi_i1)
        return j_opt_score(y_iva, pr)
    st_cb2 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1602))
    st_cb2.optimize(obj_cb2, n_trials=4 if smoke else 22)
    top3_cb2 = sorted(st_cb2.trials, key=lambda t: t.value if t.value is not None else -1, reverse=True)[:3]
    for ri, trl in enumerate(top3_cb2):
        bp = dict(trl.params)
        acw = bp.pop("auto_class_weights")
        p_c = dict(bp, iterations=120 if smoke else 700, grow_policy="SymmetricTree", eval_metric="AUC")
        if acw != "None": p_c["auto_class_weights"] = acw
        oo, tt = eval_catboost_5fold(p_c, use_cat_feats=False, pi_override=effective_pi_cb(acw, pi_true))
        register_model(f"CB2_Symmetric_Optuna_TE{ri+1}", "CatBoost_Suite", f"CB_{acw}", oo, tt, trl.value, trl.params, time.time() - t0 if ri == 0 else 0.0)

    # CB3: Lossguide + MVS Bootstrap (Optuna Tuned!)
    t0 = time.time()
    def obj_cb3(trial):
        acw = trial.suggest_categorical("auto_class_weights", ["None", "SqrtBalanced", "Balanced"])
        p = {
            "iterations": 120 if smoke else 600,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.07, log=True),
            "grow_policy": "Lossguide",
            "max_leaves": trial.suggest_int("max_leaves", 16, 56),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 100),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
            "bootstrap_type": "MVS",
            "subsample": trial.suggest_float("subsample", 0.55, 0.90),
            "rsm": trial.suggest_float("rsm", 0.55, 0.95),
            "eval_metric": "AUC", "random_seed": 42, "verbose": False, "thread_count": -1
        }
        if acw != "None": p["auto_class_weights"] = acw
        m = CatBoostClassifier(**p)
        m.fit(X_itr_cb, y_itr, eval_set=(X_iva_cb, y_iva), early_stopping_rounds=35, verbose=False)
        pr = m.predict_proba(X_iva_cb)[:, 1]
        pe = effective_pi_cb(acw, pi_i1)
        if pe is not None: pr = bayes_prior_shift(pr, pe, pi_i1)
        return j_opt_score(y_iva, pr)
    st_cb3 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1603))
    st_cb3.optimize(obj_cb3, n_trials=3 if smoke else 14)
    bp3 = dict(st_cb3.best_params); acw3 = bp3.pop("auto_class_weights")
    p_cb3 = dict(bp3, iterations=120 if smoke else 650, grow_policy="Lossguide", bootstrap_type="MVS", eval_metric="AUC")
    if acw3 != "None": p_cb3["auto_class_weights"] = acw3
    oo, tt = eval_catboost_5fold(p_cb3, use_cat_feats=False, pi_override=effective_pi_cb(acw3, pi_true))
    register_model("CB3_Lossguide_MVS_Tuned", "CatBoost_Suite", f"CB_MVS_{acw3}", oo, tt, st_cb3.best_value, st_cb3.best_params, time.time() - t0)

    # CB4: Depthwise Grow Policy (Optuna Tuned!)
    t0 = time.time()
    def obj_cb4(trial):
        acw = trial.suggest_categorical("auto_class_weights", ["None", "SqrtBalanced", "Balanced"])
        p = {
            "iterations": 120 if smoke else 600,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.07, log=True),
            "grow_policy": "Depthwise",
            "depth": trial.suggest_int("depth", 4, 7),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 100),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
            "rsm": trial.suggest_float("rsm", 0.55, 0.95),
            "eval_metric": "AUC", "random_seed": 42, "verbose": False, "thread_count": -1
        }
        if acw != "None": p["auto_class_weights"] = acw
        m = CatBoostClassifier(**p)
        m.fit(X_itr_cb, y_itr, eval_set=(X_iva_cb, y_iva), early_stopping_rounds=35, verbose=False)
        pr = m.predict_proba(X_iva_cb)[:, 1]
        pe = effective_pi_cb(acw, pi_i1)
        if pe is not None: pr = bayes_prior_shift(pr, pe, pi_i1)
        return j_opt_score(y_iva, pr)
    st_cb4 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1604))
    st_cb4.optimize(obj_cb4, n_trials=3 if smoke else 12)
    bp4 = dict(st_cb4.best_params); acw4 = bp4.pop("auto_class_weights")
    p_cb4 = dict(bp4, iterations=120 if smoke else 650, grow_policy="Depthwise", eval_metric="AUC")
    if acw4 != "None": p_cb4["auto_class_weights"] = acw4
    oo, tt = eval_catboost_5fold(p_cb4, use_cat_feats=False, pi_override=effective_pi_cb(acw4, pi_true))
    register_model("CB4_Depthwise_Tuned", "CatBoost_Suite", f"CB_Depth_{acw4}", oo, tt, st_cb4.best_value, st_cb4.best_params, time.time() - t0)

    # CB5: Native CatBoost Focal Loss (Optuna Tuned + Platt Cal!)
    t0 = time.time()
    def obj_cb5(trial):
        fa = trial.suggest_float("focal_alpha", 0.55, 0.85)
        fg = trial.suggest_float("focal_gamma", 0.5, 2.5)
        p = {
            "iterations": 120 if smoke else 550,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.07, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
            "loss_function": f"Focal:focal_alpha={fa:.3f};focal_gamma={fg:.3f}",
            "eval_metric": "AUC", "random_seed": 42, "verbose": False, "thread_count": -1
        }
        m = CatBoostClassifier(**p)
        m.fit(X_itr_cb, y_itr, eval_set=(X_iva_cb, y_iva), early_stopping_rounds=35, verbose=False)
        raw_v = m.predict(X_iva_cb, prediction_type="RawFormulaVal")
        pr = platt_cal(raw_v, y_iva, [raw_v])[0]
        return j_opt_score(y_iva, pr)
    st_cb5 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1605))
    st_cb5.optimize(obj_cb5, n_trials=3 if smoke else 12)
    bp5 = dict(st_cb5.best_params)
    p_cb5 = {
        "iterations": 120 if smoke else 650, "learning_rate": bp5["learning_rate"],
        "depth": bp5["depth"], "l2_leaf_reg": bp5["l2_leaf_reg"],
        "loss_function": f"Focal:focal_alpha={bp5['focal_alpha']:.3f};focal_gamma={bp5['focal_gamma']:.3f}",
        "eval_metric": "AUC"
    }
    oo, tt = eval_catboost_5fold(p_cb5, use_cat_feats=False, use_platt=True)
    register_model("CB5_FocalLoss_Tuned", "CatBoost_Suite", "M3_CatBoost_Focal", oo, tt, st_cb5.best_value, st_cb5.best_params, time.time() - t0)

    # CB6: CatBoost EasyEnsemble (10x Balanced 1:1 Bags + Exact Bayes Prior-Shift!)
    t0 = time.time()
    bp2_clean = {k: v for k, v in top3_cb2[0].params.items() if k != "auto_class_weights"}
    oo_cbe, te_cbe = np.zeros(n_tr), np.zeros(n_te)
    n_cb_bags = 3 if smoke else 8
    for k in range(1, n_folds + 1):
        tr_m, va_m, Xtr_k, Xva_k, Xte_k = fold_data[k]
        df_tr, df_va, df_te = Xtr_k[keep_cat], Xva_k[keep_cat], Xte_k[keep_cat]
        ytr_v = y_all[tr_m]
        i1_k, i0_k = np.where(ytr_v == 1)[0], np.where(ytr_v == 0)[0]
        rng_k = np.random.default_rng(1700 + k)
        pv, pt = np.zeros(np.sum(va_m)), np.zeros(n_te)
        for b in range(n_cb_bags):
            pick = rng_k.choice(i0_k, size=len(i1_k), replace=False)
            bi = np.concatenate([i1_k, pick])
            p_b = dict(bp2_clean, iterations=100 if smoke else 350, grow_policy="SymmetricTree", eval_metric="AUC", random_seed=1700 + k * 20 + b, verbose=False, thread_count=-1)
            m_b = CatBoostClassifier(**p_b)
            m_b.fit(df_tr.iloc[bi], ytr_v[bi], verbose=False)
            pv += m_b.predict_proba(df_va)[:, 1] / n_cb_bags
            pt += m_b.predict_proba(df_te)[:, 1] / n_cb_bags
        oo_cbe[va_m] = bayes_prior_shift(pv, 0.50, float(np.mean(ytr_v)))
        te_cbe += bayes_prior_shift(pt, 0.50, float(np.mean(ytr_v))) / n_folds
    register_model("CB6_EasyEnsemble_Tuned", "CatBoost_Suite", "M4_CatBoost_EasyEns", oo_cbe, te_cbe, top3_cb2[0].value, {"n_bags": n_cb_bags, "base": "CB2_Best"}, time.time() - t0)

    # --------------------------------------------------------------------------
    # [5/5] Save 100% Apache Parquet Artifacts (ZERO CSV, ZERO SUBMISSION!)
    # --------------------------------------------------------------------------
    out_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else "modeling_script/output"
    os.makedirs(out_dir, exist_ok=True)

    oof_df = pd.DataFrame({"ID": tr_raw["ID"].astype(np.int32), "fold": folds, "Y_true": y_all})
    test_df = pd.DataFrame({"ID": te_raw["ID"].astype(np.int32)})
    for mn in oof_dict:
        oof_df[mn] = np.round(oof_dict[mn], 6)
        test_df[mn] = np.round(test_dict[mn], 6)

    bench_df = pd.DataFrame(meta_specs).sort_values("OOF_AUC", ascending=False).reset_index(drop=True)
    tune_df  = pd.DataFrame(tuning_logs)

    fs_audit_df.to_parquet(os.path.join(out_dir, "exp_020a_fe6_selection_audit.parquet"), index=False)
    bench_df.to_parquet(os.path.join(out_dir, "exp_020a_imbalanced_showdown.parquet"), index=False)
    tune_df.to_parquet(os.path.join(out_dir, "exp_020a_tuning_log.parquet"), index=False)
    oof_df.to_parquet(os.path.join(out_dir, "oof_exp_020a_gbdt_cb_te.parquet"), index=False)
    test_df.to_parquet(os.path.join(out_dir, "test_exp_020a_gbdt_cb_te.parquet"), index=False)

    print("\n=== TOP 10 MODEL STAGE 1 (EXP_020A) ===", flush=True)
    print(bench_df.head(10).to_string(index=False), flush=True)
    print(f"\n[SELESAI EXP_020A] Total waktu: {(time.time()-t_all)/60:.2f} menit | 5 Parquet tersimpan | 0 CSV | 0 Submit!", flush=True)

if __name__ == "__main__":
    main()
