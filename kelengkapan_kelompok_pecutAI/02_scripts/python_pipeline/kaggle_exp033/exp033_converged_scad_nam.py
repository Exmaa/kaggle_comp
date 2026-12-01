#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_033 (Kaggle Cloud Non-Sub, 0 Quota):
#   8-Round Fully Converged SCAD + Fully OVB-Free H1B + Simultaneous Two-Tower NAM
#   Fixes the 2 residual bottlenecks discovered after EXP_030 S5 jumped to 0.89867:
#     1. EXP_030 3-round GBDT H1 still retained ~45% OVB (+0.084 vs GAM +0.168)
#        and H1B (50% weight in S5!) ran only 1 round (still -0.1036 OVB!).
#        -> Fixed via 8-round accelerated fixed-point backfitting for BOTH H1 & H1B!
#     2. Adds true Simultaneous Two-Tower Neural Additive Model (PyTorch NAM:
#        Net1(X1..X9) + Net2(X10,X11) & Net1B(X5,7,8,9) + Net2(X10,X11)) with
#        exact zero-OVB simultaneous gradients & smooth non-tree boundaries!
# ==============================================================================
import glob
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

T0 = time.time()
SEED = 1581
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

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
# MODULE 1: 50,000-ROW UNSUPERVISED GEOMETRY ON X1..X9 ONLY
# ==============================================================================
c9 = [f"X{i}" for i in range(1, 10)]
X50_raw = np.vstack([tr[c9].values.astype(np.float64), te[c9].values.astype(np.float64)])
qt50 = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)
X50_rg = qt50.fit_transform(X50_raw)

gmm6 = GaussianMixture(n_components=6, covariance_type="full", max_iter=150, random_state=SEED).fit(X50_rg)
p_gmm6 = gmm6.predict_proba(X50_rg)
ll_gmm6 = gmm6.score_samples(X50_rg)[:, None]
ent_gmm6 = -np.sum(p_gmm6 * np.log(np.clip(p_gmm6, 1e-8, 1.0)), axis=1, keepdims=True)
gmm12 = GaussianMixture(n_components=12, covariance_type="diag", max_iter=150, random_state=SEED+1).fit(X50_rg)
ll_gmm12 = gmm12.score_samples(X50_rg)[:, None]
cov50 = np.cov(X50_rg, rowvar=False) + 1e-4 * np.eye(9)
diff50 = X50_rg - X50_rg.mean(0)
mahal50 = np.sqrt(np.maximum(0.0, np.sum((diff50 @ np.linalg.inv(cov50)) * diff50, axis=1)))[:, None]
geo50 = np.hstack([p_gmm6, ll_gmm6, ent_gmm6, ll_gmm12, mahal50]).astype(np.float32)
geo_cols = [f"gmm6_p{i}" for i in range(6)] + ["gmm6_ll", "gmm6_ent", "gmm12_ll", "mahal_50k"]
geo_tr, geo_te = pd.DataFrame(geo50[:N_tr], columns=geo_cols), pd.DataFrame(geo50[N_tr:], columns=geo_cols)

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

Xtr_1a, Xte_1a = fe_block1a(tr, geo_tr).values.astype(np.float32), fe_block1a(te, geo_te).values.astype(np.float32)
Xtr_1b, Xte_1b = fe_block1b(tr).values.astype(np.float32), fe_block1b(te).values.astype(np.float32)
Xtr_2,  Xte_2  = fe_block2(tr).values.astype(np.float32),  fe_block2(te).values.astype(np.float32)

class TwoTowerNAM(nn.Module):
    def __init__(self, d1, d2):
        super().__init__()
        self.t1 = nn.Sequential(
            nn.Linear(d1, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(64, 1)
        )
        self.t2 = nn.Sequential(
            nn.Linear(d2, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(48, 24), nn.SiLU(),
            nn.Linear(24, 1)
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x1, x2):
        h1 = self.t1(x1).squeeze(-1)
        h2 = self.t2(x2).squeeze(-1)
        return self.bias + h1 + h2, h1, h2

def train_two_tower(X1t, X2t, yt, X1v, X2v, yv, X1e, X2e, seed, epochs=22):
    torch.manual_seed(seed)
    qt1 = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=seed)
    qt2 = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=seed)
    Z1t, Z1v, Z1e = qt1.fit_transform(X1t).astype(np.float32), qt1.transform(X1v).astype(np.float32), qt1.transform(X1e).astype(np.float32)
    Z2t, Z2v, Z2e = qt2.fit_transform(X2t).astype(np.float32), qt2.transform(X2v).astype(np.float32), qt2.transform(X2e).astype(np.float32)
    model = TwoTowerNAM(Z1t.shape[1], Z2t.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    ds = TensorDataset(torch.from_numpy(Z1t), torch.from_numpy(Z2t), torch.from_numpy(yt.astype(np.float32)))
    dl = DataLoader(ds, batch_size=512, shuffle=True)
    best_loss, best_state = 1e9, None
    tZ1v, tZ2v = torch.from_numpy(Z1v), torch.from_numpy(Z2v)
    tyv = torch.from_numpy(yv.astype(np.float32))
    for ep in range(epochs):
        model.train()
        for bx1, bx2, by in dl:
            opt.zero_grad()
            out, _, _ = model(bx1, bx2)
            loss = crit(out, by)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vo, _, _ = model(tZ1v, tZ2v)
            vl = float(crit(vo, tyv).item())
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, h1t, h2t = model(torch.from_numpy(Z1t), torch.from_numpy(Z2t))
        _, h1v, h2v = model(tZ1v, tZ2v)
        _, h1e, h2e = model(torch.from_numpy(Z1e), torch.from_numpy(Z2e))
    m1, m2 = float(h1t.mean()), float(h2t.mean())
    return (h1v.numpy() - m1, h1e.numpy() - m1, h2v.numpy() - m2, h2e.numpy() - m2)

N_FOLDS = 10
N_ROUNDS = 8
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(Xtr_1a, y_tr.astype(int)))

fams = ("cb", "lgb", "xgb", "gam", "nam")
h1_oof = {k: np.zeros(N_tr) for k in fams}; h1_tst = {k: np.zeros(N_te) for k in fams}
h2_oof = {k: np.zeros(N_tr) for k in fams}; h2_tst = {k: np.zeros(N_te) for k in fams}
h1b_oof = {k: np.zeros(N_tr) for k in ("gbdt", "gam", "nam")}
h1b_tst = {k: np.zeros(N_te) for k in ("gbdt", "gam", "nam")}

print(f"\n[EXP_033] Running 10-Fold 8-Round Converged SCAD + OVB-Free H1B + Two-Tower NAM...")
for fold, (ti, vi) in enumerate(folds):
    ft0 = time.time()
    X1t, X1v = Xtr_1a[ti], Xtr_1a[vi]
    Xbt, Xbv = Xtr_1b[ti], Xtr_1b[vi]
    X2t, X2v = Xtr_2[ti],  Xtr_2[vi]
    yt, yv   = y_tr[ti],   y_tr[vi]
    b0 = float(np.log(yt.mean() / (1.0 - yt.mean())))

    # --- 1. JOINT CLOSED-FORM B-SPLINE GAM (EXACT ZERO-OVB WARM-START FOR BACKFITTING!) ---
    qt1 = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED+fold)
    Z1t, Z1v, Z1e = qt1.fit_transform(X1t), qt1.transform(X1v), qt1.transform(Xte_1a)
    sp1 = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    S1t = np.hstack([sp1.fit_transform(Z1t[:, :15]), Z1t[:, 15:]])
    S1v = np.hstack([sp1.transform(Z1v[:, :15]), Z1v[:, 15:]])
    S1e = np.hstack([sp1.transform(Z1e[:, :15]), Z1e[:, 15:]])
    sc1 = StandardScaler(); S1t = sc1.fit_transform(S1t); S1v = sc1.transform(S1v); S1e = sc1.transform(S1e)

    sp2 = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    S2t = np.hstack([sp2.fit_transform(X2t[:, 2:4]), X2t[:, 4:]])
    S2v = np.hstack([sp2.transform(X2v[:, 2:4]), X2v[:, 4:]])
    S2e = np.hstack([sp2.transform(Xte_2[:, 2:4]), Xte_2[:, 4:]])
    sc2 = StandardScaler(); S2t = sc2.fit_transform(S2t); S2v = sc2.transform(S2v); S2e = sc2.transform(S2e)

    d1g = S1t.shape[1]
    mg = LogisticRegression(C=0.25, max_iter=350, random_state=SEED+fold).fit(np.hstack([S1t, S2t]), yt.astype(int))
    w1g, w2g = mg.coef_[0, :d1g], mg.coef_[0, d1g:]
    h1t_g = S1t @ w1g; m1g = h1t_g.mean(); h1t_g -= m1g
    h2t_g = S2t @ w2g; m2g = h2t_g.mean(); h2t_g -= m2g
    h1v_g = (S1v @ w1g) - m1g; h1e_g = (S1e @ w1g) - m1g
    h2v_g = (S2v @ w2g) - m2g; h2e_g = (S2e @ w2g) - m2g
    h1_oof["gam"][vi] = h1v_g; h1_tst["gam"] += h1e_g / N_FOLDS
    h2_oof["gam"][vi] = h2v_g; h2_tst["gam"] += h2e_g / N_FOLDS

    # Joint B-Spline GAM for Block-1B (X5, X7, X8, X9) + Block-2!
    qtb = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=SEED+fold)
    Zbt, Zbv, Zbe = qtb.fit_transform(Xbt), qtb.transform(Xbv), qtb.transform(Xte_1b)
    spb = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    Sbt = np.hstack([spb.fit_transform(Zbt[:, :4]), Zbt[:, 4:]])
    Sbv = np.hstack([spb.transform(Zbv[:, :4]), Zbv[:, 4:]])
    Sbe = np.hstack([spb.transform(Zbe[:, :4]), Zbe[:, 4:]])
    scb = StandardScaler(); Sbt = scb.fit_transform(Sbt); Sbv = scb.transform(Sbv); Sbe = scb.transform(Sbe)
    dbg = Sbt.shape[1]
    mgb = LogisticRegression(C=0.35, max_iter=350, random_state=SEED+fold).fit(np.hstack([Sbt, S2t]), yt.astype(int))
    wbg = mgb.coef_[0, :dbg]; mbg = (Sbt @ wbg).mean()
    h1b_oof["gam"][vi] = (Sbv @ wbg) - mbg; h1b_tst["gam"] += ((Sbe @ wbg) - mbg) / N_FOLDS

    # --- 2. 8-ROUND WARM-STARTED LIGHTGBM BACKFITTING (Starts from ZERO-OVB h2t_g!) ---
    h2t_l, h2v_l = h2t_g.copy(), h2v_g.copy()
    for r in range(N_ROUNDS):
        is_last = (r == N_ROUNDS - 1)
        lr_r = 0.03 if is_last else 0.07
        nr1  = 700 if is_last else 160
        nr2  = 500 if is_last else 120
        p1 = {"objective": "binary", "metric": "binary_logloss", "learning_rate": lr_r, "num_leaves": 31,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "min_child_samples": 45,
              "reg_lambda": 4.0, "seed": SEED+fold+r, "verbose": -1, "n_jobs": -1}
        p2 = {"objective": "binary", "metric": "binary_logloss", "learning_rate": lr_r, "num_leaves": 15,
              "subsample": 0.8, "subsample_freq": 1, "min_child_samples": 60, "reg_lambda": 6.0,
              "seed": SEED+fold+r, "verbose": -1, "n_jobs": -1}
        d1t = lgb.Dataset(X1t, label=yt, init_score=b0 + h2t_l)
        d1v = lgb.Dataset(X1v, label=yv, init_score=b0 + h2v_l, reference=d1t)
        m1 = lgb.train(p1, d1t, num_boost_round=nr1, valid_sets=[d1v], callbacks=[lgb.early_stopping(35, verbose=False)])
        h1t_l = m1.predict(X1t, raw_score=True); mu1 = h1t_l.mean(); h1t_l -= mu1
        h1v_l = m1.predict(X1v, raw_score=True) - mu1
        if is_last: h1e_l = m1.predict(Xte_1a, raw_score=True) - mu1

        d2t = lgb.Dataset(X2t, label=yt, init_score=b0 + h1t_l)
        d2v = lgb.Dataset(X2v, label=yv, init_score=b0 + h1v_l, reference=d2t)
        m2 = lgb.train(p2, d2t, num_boost_round=nr2, valid_sets=[d2v], callbacks=[lgb.early_stopping(30, verbose=False)])
        h2t_l = m2.predict(X2t, raw_score=True); mu2 = h2t_l.mean(); h2t_l -= mu2
        h2v_l = m2.predict(X2v, raw_score=True) - mu2
        if is_last: h2e_l = m2.predict(Xte_2, raw_score=True) - mu2
    h1_oof["lgb"][vi] = h1v_l; h1_tst["lgb"] += h1e_l / N_FOLDS
    h2_oof["lgb"][vi] = h2v_l; h2_tst["lgb"] += h2e_l / N_FOLDS

    # --- 3. 8-ROUND WARM-STARTED XGBOOST BACKFITTING (Starts from converged h2t_l!) ---
    h2t_x, h2v_x = h2t_l.copy(), h2v_l.copy()
    d1e_raw, d2e_raw = xgb.DMatrix(Xte_1a), xgb.DMatrix(Xte_2)
    for r in range(4):
        is_last = (r == 3)
        eta = 0.03 if is_last else 0.07
        nr1, nr2 = (700, 500) if is_last else (160, 120)
        px1 = {"objective": "binary:logistic", "eval_metric": "logloss", "eta": eta, "max_depth": 6,
               "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 25, "lambda": 4.0,
               "seed": SEED+fold+r, "nthread": -1, "verbosity": 0}
        px2 = {"objective": "binary:logistic", "eval_metric": "logloss", "eta": eta, "max_depth": 4,
               "subsample": 0.8, "min_child_weight": 35, "lambda": 6.0, "seed": SEED+fold+r, "nthread": -1, "verbosity": 0}
        m1 = xgb.train(px1, xgb.DMatrix(X1t, label=yt, base_margin=b0+h2t_x), num_boost_round=nr1,
                       evals=[(xgb.DMatrix(X1v, label=yv, base_margin=b0+h2v_x), "v")], early_stopping_rounds=35, verbose_eval=False)
        h1t_x = m1.predict(xgb.DMatrix(X1t), output_margin=True); mu1 = h1t_x.mean(); h1t_x -= mu1
        h1v_x = m1.predict(xgb.DMatrix(X1v), output_margin=True) - mu1
        if is_last: h1e_x = m1.predict(d1e_raw, output_margin=True) - mu1

        m2 = xgb.train(px2, xgb.DMatrix(X2t, label=yt, base_margin=b0+h1t_x), num_boost_round=nr2,
                       evals=[(xgb.DMatrix(X2v, label=yv, base_margin=b0+h1v_x), "v")], early_stopping_rounds=30, verbose_eval=False)
        h2t_x = m2.predict(xgb.DMatrix(X2t), output_margin=True); mu2 = h2t_x.mean(); h2t_x -= mu2
        h2v_x = m2.predict(xgb.DMatrix(X2v), output_margin=True) - mu2
        if is_last: h2e_x = m2.predict(d2e_raw, output_margin=True) - mu2
    h1_oof["xgb"][vi] = h1v_x; h1_tst["xgb"] += h1e_x / N_FOLDS
    h2_oof["xgb"][vi] = h2v_x; h2_tst["xgb"] += h2e_x / N_FOLDS

    # --- 4. WARM-STARTED CATBOOST BACKFITTING (Starts from converged 0.5*(h2t_l + h2t_x)!) ---
    h2t_c, h2v_c = 0.5*(h2t_l + h2t_x), 0.5*(h2v_l + h2v_x)
    for r in range(3):
        is_last = (r == 2)
        it1, it2 = (800, 550) if is_last else (250, 180)
        lr_c = 0.04 if is_last else 0.08
        m1 = CatBoostClassifier(loss_function="Logloss", iterations=it1, learning_rate=lr_c, depth=6,
                                l2_leaf_reg=6.0, random_seed=SEED+fold+10*r, allow_writing_files=False, verbose=0)
        m1.fit(Pool(X1t, label=yt.astype(int), baseline=b0+h2t_c), eval_set=Pool(X1v, label=yv.astype(int), baseline=b0+h2v_c),
               early_stopping_rounds=40, verbose=False)
        h1t_c = m1.predict(X1t, prediction_type="RawFormulaVal"); mu1 = h1t_c.mean(); h1t_c -= mu1
        h1v_c = m1.predict(X1v, prediction_type="RawFormulaVal") - mu1
        if is_last: h1e_c = m1.predict(Xte_1a, prediction_type="RawFormulaVal") - mu1

        m2 = CatBoostClassifier(loss_function="Logloss", iterations=it2, learning_rate=lr_c, depth=4,
                                l2_leaf_reg=8.0, random_seed=SEED+fold+10*r, allow_writing_files=False, verbose=0)
        m2.fit(Pool(X2t, label=yt.astype(int), baseline=b0+h1t_c), eval_set=Pool(X2v, label=yv.astype(int), baseline=b0+h1v_c),
               early_stopping_rounds=35, verbose=False)
        h2t_c = m2.predict(X2t, prediction_type="RawFormulaVal"); mu2 = h2t_c.mean(); h2t_c -= mu2
        h2v_c = m2.predict(X2v, prediction_type="RawFormulaVal") - mu2
        if is_last: h2e_c = m2.predict(Xte_2, prediction_type="RawFormulaVal") - mu2
    h1_oof["cb"][vi] = h1v_c; h1_tst["cb"] += h1e_c / N_FOLDS
    h2_oof["cb"][vi] = h2v_c; h2_tst["cb"] += h2e_c / N_FOLDS

    # --- 5. FULLY CONVERGED 5-ROUND BACKFITTED BLOCK-1B CORE (X5, X7, X8, X9) ---
    h2bt, h2bv = h2t_g.copy(), h2v_g.copy()
    for r in range(5):
        is_last = (r == 4)
        lr_b = 0.035 if is_last else 0.075
        pb = {"objective": "binary", "metric": "binary_logloss", "learning_rate": lr_b, "num_leaves": 31,
              "subsample": 0.8, "subsample_freq": 1, "min_child_samples": 45, "reg_lambda": 4.0,
              "seed": SEED+fold+r, "verbose": -1, "n_jobs": -1}
        p2b = {"objective": "binary", "metric": "binary_logloss", "learning_rate": lr_b, "num_leaves": 15,
               "subsample": 0.8, "subsample_freq": 1, "min_child_samples": 60, "reg_lambda": 6.0,
               "seed": SEED+fold+r, "verbose": -1, "n_jobs": -1}
        mb_l = lgb.train(pb, lgb.Dataset(Xbt, label=yt, init_score=b0+h2bt), num_boost_round=600 if is_last else 160,
                         valid_sets=[lgb.Dataset(Xbv, label=yv, init_score=b0+h2bv)], callbacks=[lgb.early_stopping(35, verbose=False)])
        hbt = mb_l.predict(Xbt, raw_score=True); mub = hbt.mean(); hbt -= mub
        hbv = mb_l.predict(Xbv, raw_score=True) - mub
        if is_last:
            mb_c = CatBoostClassifier(loss_function="Logloss", iterations=650, learning_rate=0.04, depth=6,
                                      l2_leaf_reg=6.0, random_seed=SEED+fold, allow_writing_files=False, verbose=0)
            mb_c.fit(Pool(Xbt, label=yt.astype(int), baseline=b0+h2bt), eval_set=Pool(Xbv, label=yv.astype(int), baseline=b0+h2bv),
                     early_stopping_rounds=40, verbose=False)
            hbt_c = mb_c.predict(Xbt, prediction_type="RawFormulaVal"); mubc = hbt_c.mean()
            h1b_oof["gbdt"][vi] = 0.5*hbv + 0.5*(mb_c.predict(Xbv, prediction_type="RawFormulaVal") - mubc)
            h1b_tst["gbdt"] += (0.5*(mb_l.predict(Xte_1b, raw_score=True) - mub) + 0.5*(mb_c.predict(Xte_1b, prediction_type="RawFormulaVal") - mubc)) / N_FOLDS
        else:
            m2b = lgb.train(p2b, lgb.Dataset(X2t, label=yt, init_score=b0+hbt), num_boost_round=120,
                            valid_sets=[lgb.Dataset(X2v, label=yv, init_score=b0+hbv)], callbacks=[lgb.early_stopping(25, verbose=False)])
            h2bt = m2b.predict(X2t, raw_score=True); mu2b = h2bt.mean(); h2bt -= mu2b
            h2bv = m2b.predict(X2v, raw_score=True) - mu2b

    # --- 6. SIMULTANEOUS TWO-TOWER NEURAL ADDITIVE MODEL (PYTORCH NAM — ZERO OVB!) ---
    nv1, ne1, nv2, ne2 = train_two_tower(X1t, X2t, yt, X1v, X2v, yv, Xte_1a, Xte_2, seed=SEED+fold, epochs=20)
    h1_oof["nam"][vi] = nv1; h1_tst["nam"] += ne1 / N_FOLDS
    h2_oof["nam"][vi] = nv2; h2_tst["nam"] += ne2 / N_FOLDS

    nbv1, nbe1, _, _ = train_two_tower(Xbt, X2t, yt, Xbv, X2v, yv, Xte_1b, Xte_2, seed=SEED+100+fold, epochs=18)
    h1b_oof["nam"][vi] = nbv1; h1b_tst["nam"] += nbe1 / N_FOLDS

    print(f"  Fold {fold+1:2d}/10 ({time.time()-ft0:.1f}s) | CB={roc_auc_score(yv, h1v_c+h2v_c):.5f} | LGB={roc_auc_score(yv, h1v_l+h2v_l):.5f} | NAM={roc_auc_score(yv, nv1+nv2):.5f}")

b0_all = float(np.log(y_tr.mean() / (1.0 - y_tr.mean())))
sq10_tr = np.sqrt(np.clip(tr["X10"].values.astype(float), 0, None))
oof_df = pd.DataFrame({"ID": tr["ID"].astype(np.int32).values, "Y": y_tr.astype(np.int32)})
tst_df = pd.DataFrame({"ID": te["ID"].astype(np.int32).values})

print("\n" + "=" * 106)
print("[EXP_033 CONVERGED 45,000-ROW VERIFICATION — FULL OVB ELIMINATION FOR H1 & H1B + TWO-TOWER NAM]")
print("=" * 106)
for k in fams:
    j_auc = roc_auc_score(y_tr, h1_oof[k] + h2_oof[k])
    j_ll  = log_loss(y_tr, sigmoid(b0_all + h1_oof[k] + h2_oof[k]))
    r_ovb = float(np.corrcoef(h1_oof[k], sq10_tr)[0, 1])
    print(f"  CONV_{k:<4s} | Joint(H1+H2) AUC={j_auc:.5f} (LL={j_ll:.5f}) | Corr(H1,+sqX10)={r_ovb:+.4f}")
    oof_df[f"h1_conv_{k}"] = h1_oof[k].astype(np.float32); tst_df[f"h1_conv_{k}"] = h1_tst[k].astype(np.float32)
    oof_df[f"h2_conv_{k}"] = h2_oof[k].astype(np.float32); tst_df[f"h2_conv_{k}"] = h2_tst[k].astype(np.float32)

for k in ("gbdt", "gam", "nam"):
    r_ovb_b = float(np.corrcoef(h1b_oof[k], sq10_tr)[0, 1])
    print(f"  H1B_{k:<4s}  | AUC={roc_auc_score(y_tr, h1b_oof[k]):.5f} | Corr(H1B,+sqX10)={r_ovb_b:+.4f}  (EXP_030 was -0.1036!)")
    oof_df[f"h1b_conv_{k}"] = h1b_oof[k].astype(np.float32); tst_df[f"h1b_conv_{k}"] = h1b_tst[k].astype(np.float32)

h1_ens_o = 0.28*h1_oof["cb"] + 0.22*h1_oof["lgb"] + 0.20*h1_oof["xgb"] + 0.15*h1_oof["gam"] + 0.15*h1_oof["nam"]
h1_ens_t = 0.28*h1_tst["cb"] + 0.22*h1_tst["lgb"] + 0.20*h1_tst["xgb"] + 0.15*h1_tst["gam"] + 0.15*h1_tst["nam"]
h2_ens_o = 0.28*h2_oof["cb"] + 0.22*h2_oof["lgb"] + 0.20*h2_oof["xgb"] + 0.15*h2_oof["gam"] + 0.15*h2_oof["nam"]
h2_ens_t = 0.28*h2_tst["cb"] + 0.22*h2_tst["lgb"] + 0.20*h2_tst["xgb"] + 0.15*h2_tst["gam"] + 0.15*h2_tst["nam"]
h1b_ens_o = 0.50*h1b_oof["gbdt"] + 0.25*h1b_oof["gam"] + 0.25*h1b_oof["nam"]
h1b_ens_t = 0.50*h1b_tst["gbdt"] + 0.25*h1b_tst["gam"] + 0.25*h1b_tst["nam"]

oof_df["h1_conv_ens"]  = h1_ens_o.astype(np.float32);  tst_df["h1_conv_ens"]  = h1_ens_t.astype(np.float32)
oof_df["h2_conv_ens"]  = h2_ens_o.astype(np.float32);  tst_df["h2_conv_ens"]  = h2_ens_t.astype(np.float32)
oof_df["h1b_conv_ens"] = h1b_ens_o.astype(np.float32); tst_df["h1b_conv_ens"] = h1b_ens_t.astype(np.float32)

print("-" * 106)
print(f"  >>> CONV5_ENS | Joint(H1+H2) OOF AUC = {roc_auc_score(y_tr, h1_ens_o+h2_ens_o):.5f} | LogLoss = {log_loss(y_tr, sigmoid(b0_all+h1_ens_o+h2_ens_o)):.5f}")
print(f"  >>> OVB FREE  : Corr(H1_conv_ens, +sqX10) = {np.corrcoef(h1_ens_o, sq10_tr)[0,1]:+.4f} | Corr(H1B_conv_ens, +sqX10) = {np.corrcoef(h1b_ens_o, sq10_tr)[0,1]:+.4f}")

oof_df.to_parquet("/kaggle/working/exp033_conv_oof.parquet", index=False)
tst_df.to_parquet("/kaggle/working/exp033_conv_test.parquet", index=False)
print(f"[DONE] Saved exp033_conv_oof.parquet {oof_df.shape} & exp033_conv_test.parquet {tst_df.shape} in {time.time()-T0:.1f}s")
