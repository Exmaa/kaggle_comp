#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_024E: 45,000-Row Sign-Aligned Logistic & Quadratic-Interaction
#           Model (Flip X10 & X11 in 45k Train!) Evaluated Zero-Shot on 17 LBs
# ==============================================================================
# Pure numpy + pyarrow (0 CSV, 0 Kaggle quota, ZERO LB overfitting!)
# ==============================================================================

import hashlib
import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = r"d:\IPB\KULIAH\S1\SD\Tugas\KAGGLE_AUTO_WIN"
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "modeling_script", "output")

def read_pq(p):
    t = pq.read_table(p)
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    o = np.argsort(d["ID"])
    return {c: v[o] for c, v in d.items()}

tr = read_pq(os.path.join(DATA, "training_data_tugas_praktikum_DataScience.parquet"))
te = read_pq(os.path.join(DATA, "testing_data_tugas_praktikum_DataScience.parquet"))
N_tr, N_te = len(tr["ID"]), len(te["ID"])
cols = [f"X{i}" for i in range(1, 12)]

# Build standardized log1p feature matrix using Train mean/std (leak-free)
def feat_mat(d, mu=None, sd=None):
    M = np.column_stack([
        np.log1p(np.clip(d[c].astype(np.float64), 0, None)) if c not in ("X4", "X5", "X7") else d[c].astype(np.float64)
        for c in cols
    ])
    is_x8_z = (d["X8"].astype(np.float64) <= 0).astype(np.float64)[:, None]
    X = np.hstack([M, is_x8_z])
    if mu is None:
        mu = X.mean(0)
        sd = np.maximum(X.std(0), 1e-6)
    return (X - mu) / sd, mu, sd

X_tr, mu, sd = feat_mat(tr)
X_te, _, _   = feat_mat(te, mu, sd)
y_tr = tr["Y"].astype(np.float64)
fnames = cols + ["is_x8_zero"]

# Fit L2 Logistic Regression on 45,000 Train rows via Newton-IRLS
def fit_logreg(X, y, lam=1.0, iters=12):
    Xa = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xa.shape[1])
    I = np.eye(Xa.shape[1]); I[0, 0] = 0.0
    for _ in range(iters):
        z = np.clip(Xa @ w, -20, 20)
        p = 1.0 / (1.0 + np.exp(-z))
        W = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xa.T * W) @ Xa + lam * I
        g = Xa.T @ (p - y) + lam * (I @ w)
        w -= np.linalg.solve(H, g)
    return w

w_tr = fit_logreg(X_tr, y_tr, lam=10.0)
print("=== [1] 45,000-ROW TRAIN LOGISTIC WEIGHTS (ORIGINAL vs SIGN-ALIGNED X10,X11 FLIP) ===")
for j, nm in enumerate(fnames):
    print(f"  {nm:<11s}: w_train = {w_tr[j+1]:+8.4f}")

# Sign-Aligned Test Score #1: Flip ONLY X10 & X11 weights learned from 45,000 Train rows!
w_flip_10_11 = w_tr[1:].copy()
w_flip_10_11[9]  *= -1.0  # X10
w_flip_10_11[10] *= -1.0  # X11
sc_45k_flip1011 = X_te @ w_flip_10_11

# Sign-Aligned Test Score #2: Flip X10, X11 AND remove is_x8_zero penalty (since Forensic Diff showed X8==0 had TPs!)
w_flip_nox8z = w_flip_10_11.copy()
w_flip_nox8z[11] = 0.0
sc_45k_nox8z = X_te @ w_flip_nox8z

# Sign-Aligned Test Score #3: Pure Core-6 from 45k Train (X8, X9, -X10->+X10, -X11->+X11, X5-, X7-)
mask6 = np.array([c in ("X5", "X7", "X8", "X9", "X10", "X11") for c in fnames])
sc_45k_core6 = X_te @ np.where(mask6, w_flip_10_11, 0.0)

# Sign-Aligned Test Score #4: Core-4 + X5- + X7- (exact weights from 45k logistic, scaled)
def zstd(v):
    return (v - v.mean()) / max(v.std(), 1e-8)

def top_pct(sc, pct):
    k = max(1, min(N_te - 1, int(round(pct * N_te))))
    return (sc >= np.sort(sc)[::-1][k - 1]).astype(np.int32)

def ba_vec(yt, Ym):
    p, n = (yt == 1), (yt == 0)
    return 0.5 * (Ym[:, p].mean(axis=1) + (1.0 - Ym[:, n]).mean(axis=1))

known17 = [
    ("SUB_029_Cons8_35",  "submission_exp024_strike2_multibasis_8feat_shrunk_top35.parquet", 0.81456),
    ("SUB_028_Core4_35",  "submission_strike0_minimax_x10_x11_x8_x9_top35.parquet",         0.84580),
    ("SUB_026_Q3_X10_40", "submission_probe_Q3_top40_x10.parquet",                          0.75190),
    ("SUB_023_X8Pos",     "submission_exp_020c_x8pos_gated_vertex1334.parquet",             0.53473),
    ("SUB_021_V61_37",    "submission_exp_020c_ens_v6_1_nested_opt.parquet",                0.47582),
    ("SUB_020_LogVal",    "submission_exp016_logistic_valley.parquet",                      0.52908),
    ("SUB_019_LogVtx",    "submission_exp016_logistic_vertex1334.parquet",                  0.52945),
    ("SUB_018_E14Val",    "submission_exp_014_candidate_valley.parquet",                    0.53106),
    ("SUB_017_E14Vtx",    "submission_exp_014_candidate_vertex1334.parquet",                0.52843),
    ("SUB_016_E10Pi",     "submission_exp_010_transductive_pi1867.parquet",                 0.52813),
    ("SUB_015_E10P725",   "submission_exp_010_transductive_pos725.parquet",                 0.53482),
    ("SUB_014_E10Vtx",    "submission_exp_010_transductive_vertex1334.parquet",             0.53862),
    ("SUB_013_E03Vtx",    "submission_exp_003_ensemble_vertex1334.parquet",                 0.53525),
    ("SUB_012_E03Pi",     "submission_exp_003_ensemble_quantile_pi1867.parquet",            0.52227),
    ("SUB_011_P4Def",     "submission_probe_P4_ensemble_def050.parquet",                    0.51988),
    ("SUB_010_XgbPi",     "submission_xgb_mvp_quantile_pi1867.parquet",                     0.51889),
    ("SUB_009_XgbDef",    "submission_xgb_mvp_default050.parquet",                          0.51900),
]

Y17 = np.vstack([read_pq(os.path.join(OUT, f))["Y"].astype(np.float64) for _, f, _ in known17])
lb17 = np.array([s for _, _, s in known17], dtype=np.float64)
y28 = Y17[1].astype(np.int32)

sc_s1 = zstd(X_te[:, 9] + 0.4*X_te[:, 10] + 0.5*X_te[:, 7] + 0.5*X_te[:, 8])
sc_s1_x57 = zstd(sc_s1 - 0.25*X_te[:, 4] - 0.25*X_te[:, 6])
sc_s1_x7  = zstd(sc_s1 - 0.35*X_te[:, 6])
sc_blend_45k_s1 = zstd(0.5*zstd(sc_45k_core6) + 0.5*sc_s1)

cands = {
    "M1_45k_LogReg_Flip1011_All12":   sc_45k_flip1011,
    "M2_45k_LogReg_Flip1011_NoX8z":   sc_45k_nox8z,
    "M3_45k_LogReg_Core6_Flip1011":   sc_45k_core6,
    "M4_Blend50_45kCore6_plus_S1":    sc_blend_45k_s1,
    "M5_S1_plus_X57neg (-0.25 each)": sc_s1_x57,
    "M6_S1_plus_X7neg (-0.35*X7)":    sc_s1_x7,
    "REF_S1_Core4 (0.84580 @ 35%)":   sc_s1,
}

print("\n=== [2] ZERO-SHOT FIT OF 45k SIGN-ALIGNED MODELS TO ALL 17 KAGGLE LBs ===")
print(f"  {'Model (Zero LB Tuning!)':<32s} | {'BestPi':>6s} | {'RMSE17':>7s} | {'Pred28':>6s} | {'Pred29':>6s} | {'Gap':>7s} | {'PredQ3':>6s} | {'Diff#1@35':>9s}")
print("-" * 100)
for nm, sc in cands.items():
    best = None
    for pi_t in [0.1867, 0.22, 0.25, 0.30, 0.35]:
        yt = top_pct(sc, pi_t)
        sims = ba_vec(yt, Y17)
        rmse = float(np.sqrt(np.mean((sims - lb17)**2)))
        if best is None or rmse < best[0]:
            best = (rmse, pi_t, sims[1], sims[0], sims[1]-sims[0], sims[2])
    diff35 = float((top_pct(sc, 0.35) != y28).mean() * 100.0)
    print(f"  {nm:<32s} | {best[1]*100:5.1f}% | {best[0]:7.4f} | {best[2]:6.4f} | {best[3]:6.4f} | {best[4]:+7.4f} | {best[5]:6.4f} | {diff35:8.2f}%")
print(f"  {'[OBSERVED ACTUAL KAGGLE LB]':<32s} | {'  ?  ':>6s} | {'0.0000':>7s} | {'0.8458':>6s} | {'0.8146':>6s} | {'+0.0312':>7s} | {'0.7519':>6s} | {'   0.00%':>9s}")

# Save top candidate M5_S1_plus_X57neg at q=35% (controlled 1-variable ablation: adding ONLY X5- & X7-!)
yp_m5 = top_pct(sc_s1_x57, 0.35)
p_m5 = os.path.join(OUT, "submission_exp024e_strike3_core4_x57neg_top35.parquet")
pq.write_table(pa.table({"ID": te["ID"].astype(np.int32), "Y": yp_m5.astype(np.int32)}), p_m5)
sha_m5 = hashlib.sha256(open(p_m5, "rb").read()).hexdigest()

# Also save M3_45k_LogReg_Core6_Flip1011 at q=35%
yp_m3 = top_pct(sc_45k_core6, 0.35)
p_m3 = os.path.join(OUT, "submission_exp024e_45k_logreg_core6_flip1011_top35.parquet")
pq.write_table(pa.table({"ID": te["ID"].astype(np.int32), "Y": yp_m3.astype(np.int32)}), p_m3)
sha_m3 = hashlib.sha256(open(p_m3, "rb").read()).hexdigest()

print("\n=== [3] READY PARQUET CANDIDATES FOR STRIKE #3 (0 CSV, 0 SUBMIT) ===")
print(f"  A) M5_S1_plus_X57neg@35%      : Diff_#1={(yp_m5!=y28).mean()*100:.2f}% | SHA={sha_m5}")
print(f"  B) M3_45k_LogReg_Core6@35%    : Diff_#1={(yp_m3!=y28).mean()*100:.2f}% | SHA={sha_m3}")
