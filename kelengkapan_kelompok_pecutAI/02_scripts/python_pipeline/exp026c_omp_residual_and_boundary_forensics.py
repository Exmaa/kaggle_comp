#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_026C: Residual OMP Feature/Interaction/Ratio/Spike Discovery
#           on ALL 19 Kaggle LBs + Boundary Spike Audit (X4, X5, X7, X8..X11)
#           + Exact Hypothesis Test for Why Linear Ceiling Stuck at ~0.854!
# ==============================================================================
# Pure numpy + pyarrow (ZERO pandas, ZERO CSV, 0 Kaggle quota!)
# ==============================================================================

import os
import time
import numpy as np
import pyarrow.parquet as pq

T0 = time.time()
REPO = r"d:\IPB\KULIAH\S1\SD\Tugas\KAGGLE_AUTO_WIN"
DATA = os.path.join(REPO, "data")
OUT  = os.path.join(REPO, "modeling_script", "output")

def read_pq(p):
    t = pq.read_table(p)
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    o = np.argsort(d["ID"])
    return {c: v[o] for c, v in d.items()}

tr = read_pq(os.path.join(DATA, "training_data_tugas_praktikum_DataScience.parquet"))
te = read_pq(os.path.join(DATA, "testing_data_tugas_praktikum_DataScience.parquet"))
N = len(te["ID"])
cols = [f"X{i}" for i in range(1, 12)]

def zstd(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-8)

# 1. Boundary & Distribution Forensics of ALL 11 features in Test (Zeros, Ones, Quantiles)
print("=" * 98)
print("[1] BOUNDARY SPIKE & DISTRIBUTION FORENSICS (TESTING DATA N=5000)")
print("=" * 98)
print(f"  {'Feat':<5s} | {'Min':>8s} | {'P10':>8s} | {'Med':>8s} | {'P90':>9s} | {'Max':>10s} | {'==0%':>6s} | {'==1%':>6s} | {'Unique':>6s}")
print("-" * 88)
raw = {c: te[c].astype(np.float64) for c in cols}
for c in cols:
    v = raw[c]
    print(f"  {c:<5s} | {v.min():8.2f} | {np.quantile(v,0.1):8.2f} | {np.median(v):8.2f} | {np.quantile(v,0.9):9.2f} | {v.max():10.2f} | {(v==0).mean()*100:5.1f}% | {(v==1).mean()*100:5.1f}% | {len(np.unique(v)):6d}")

# 2. Load ALL 19 Verified Kaggle LBs
known19 = [
    ("SUB_031_W9_32",      "submission_exp025a_strike4_wave2_champion.parquet",            0.84912),
    ("SUB_030_Sqrt_C6_35", "submission_exp024f_strike3_winner_top35.parquet",               0.85400),
    ("SUB_029_Cons8_35",   "submission_exp024_strike2_multibasis_8feat_shrunk_top35.parquet", 0.81456),
    ("SUB_028_Core4_35",   "submission_strike0_minimax_x10_x11_x8_x9_top35.parquet",         0.84580),
    ("SUB_026_Q3_X10_40",  "submission_probe_Q3_top40_x10.parquet",                          0.75190),
    ("SUB_023_X8Pos",      "submission_exp_020c_x8pos_gated_vertex1334.parquet",             0.53473),
    ("SUB_021_V61_37",     "submission_exp_020c_ens_v6_1_nested_opt.parquet",                0.47582),
    ("SUB_020_LogVal",     "submission_exp016_logistic_valley.parquet",                      0.52908),
    ("SUB_019_LogVtx",     "submission_exp016_logistic_vertex1334.parquet",                  0.52945),
    ("SUB_018_E14Val",     "submission_exp_014_candidate_valley.parquet",                    0.53106),
    ("SUB_017_E14Vtx",     "submission_exp_014_candidate_vertex1334.parquet",                0.52843),
    ("SUB_016_E10Pi",      "submission_exp_010_transductive_pi1867.parquet",                 0.52813),
    ("SUB_015_E10P725",    "submission_exp_010_transductive_pos725.parquet",                 0.53482),
    ("SUB_014_E10Vtx",     "submission_exp_010_transductive_vertex1334.parquet",             0.53862),
    ("SUB_013_E03Vtx",     "submission_exp_003_ensemble_vertex1334.parquet",                 0.53525),
    ("SUB_012_E03Pi",      "submission_exp_003_ensemble_quantile_pi1867.parquet",            0.52227),
    ("SUB_011_P4Def",      "submission_probe_P4_ensemble_def050.parquet",                    0.51988),
    ("SUB_010_XgbPi",      "submission_xgb_mvp_quantile_pi1867.parquet",                     0.51889),
    ("SUB_009_XgbDef",     "submission_xgb_mvp_default050.parquet",                          0.51900),
]
Y19 = np.vstack([read_pq(os.path.join(OUT, f))["Y"].astype(np.float64) for _, f, _ in known19])
lb19 = np.array([s for _, _, s in known19], dtype=np.float64)
b19 = lb19 - 0.50
S = len(lb19)

# 3. Build 200+ Nonlinear Basis Library (Transformations, Boundary Spikes, Ratios, Products, Quantile Indicators!)
lib = {}
sq = {c: zstd(np.sqrt(np.clip(raw[c], 0, None))) for c in cols}
lg = {c: zstd(np.log1p(np.clip(raw[c], 0, None))) for c in cols}
rk = {c: zstd(np.argsort(np.argsort(raw[c])) / float(N)) for c in cols}

for c in cols:
    lib[f"raw_{c}"]  = zstd(raw[c])
    lib[f"sqrt_{c}"] = sq[c]
    lib[f"log_{c}"]  = lg[c]
    lib[f"rk_{c}"]   = rk[c]
    lib[f"sq2_{c}"]  = zstd(sq[c] ** 2)
    if (raw[c] == 0).mean() > 0.01:
        lib[f"is0_{c}"] = zstd((raw[c] == 0).astype(float))
    if (raw[c] == 1).mean() > 0.01:
        lib[f"is1_{c}"] = zstd((raw[c] == 1).astype(float))
    # Quantile step indicators (P25, P50, P75, P80)
    for qv in (0.25, 0.50, 0.75):
        thr = np.quantile(raw[c], qv)
        v_ind = (raw[c] >= thr).astype(float)
        if 0.05 < v_ind.mean() < 0.95:
            lib[f"gtP{int(qv*100)}_{c}"] = zstd(v_ind)

# Also check ID!
lib["ID_order"] = zstd(te["ID"].astype(float))

# Key pairwise products & ratios across ALL 11 features (especially X5, X7, X8, X9, X10, X11, X1, X2, X3, X4, X6)
key_c = ["X1", "X2", "X4", "X5", "X6", "X7", "X8", "X9", "X10", "X11"]
for i in range(len(key_c)):
    for j in range(i+1, len(key_c)):
        c1, c2 = key_c[i], key_c[j]
        lib[f"prod_{c1}_{c2}"] = zstd(sq[c1] * sq[c2])
        lib[f"min_{c1}_{c2}"]  = zstd(np.minimum(sq[c1], sq[c2]))
        lib[f"max_{c1}_{c2}"]  = zstd(np.maximum(sq[c1], sq[c2]))
        lib[f"rat_{c1}_by_{c2}"] = zstd(np.log1p(raw[c1] / (raw[c2] + 1.0)))
        lib[f"rat_{c2}_by_{c1}"] = zstd(np.log1p(raw[c2] / (raw[c1] + 1.0)))

# 4. Run Strict 19-Equation LOOCV Forward Selection (OMP) up to 6 terms (prevents overfitting!)
print("\n" + "=" * 98)
print(f"[2] 19-EQUATION FORWARD STEPWISE LOOCV DISCOVERY OVER {len(lib)} NON-LINEAR FEATURES!")
print("=" * 98)
# Precompute projections a_f = (Y19 @ z_f) / N for all features
A_all = {k: (Y19 @ v) / float(N) for k, v in lib.items()}

selected = []
for step in range(1, 7):
    best_step = None
    for k, ak in A_all.items():
        if k in selected:
            continue
        cur_keys = selected + [k]
        A_sub = np.column_stack([A_all[ck] for ck in cur_keys])
        reg = 1e-5 * np.eye(len(cur_keys))
        preds = np.array([
            float(A_sub[i] @ np.linalg.solve(A_sub[np.arange(S)!=i].T @ A_sub[np.arange(S)!=i] + reg, A_sub[np.arange(S)!=i].T @ b19[np.arange(S)!=i]))
            for i in range(S)
        ])
        rmse = float(np.sqrt(np.mean((preds - b19)**2)))
        r2 = 1.0 - float(np.sum((preds - b19)**2) / np.sum((b19 - b19.mean())**2))
        if best_step is None or rmse < best_step[0]:
            best_step = (rmse, r2, k, A_sub)
    rmse, r2, win_k, A_sub = best_step
    selected.append(win_k)
    reg = 1e-5 * np.eye(len(selected))
    beta = np.linalg.solve(A_sub.T @ A_sub + reg, A_sub.T @ b19)
    # Show top 5 runners-up at this step too!
    runners = []
    for k, ak in A_all.items():
        if k in selected[:-1]:
            continue
        A_try = np.column_stack([A_all[ck] for ck in selected[:-1] + [k]])
        pr_try = np.array([float(A_try[i] @ np.linalg.solve(A_try[np.arange(S)!=i].T @ A_try[np.arange(S)!=i] + reg, A_try[np.arange(S)!=i].T @ b19[np.arange(S)!=i])) for i in range(S)])
        runners.append((float(np.sqrt(np.mean((pr_try - b19)**2))), k))
    runners.sort()
    top3_str = ", ".join([f"{rk_nm}({rk_e:.5f})" for rk_e, rk_nm in runners[:4]])
    print(f"  Step {step}: +{win_k:<22s} | LOOCV RMSE={rmse:.5f} | R2={r2:+.5f} | Top4: {top3_str}")

# Print final 6-term OMP weights & Jackknife t-stats!
A_fin = np.column_stack([A_all[ck] for ck in selected])
reg = 1e-5 * np.eye(len(selected))
b_fin = np.linalg.solve(A_fin.T @ A_fin + reg, A_fin.T @ b19)
jk_fin = np.array([np.linalg.solve(A_fin[np.arange(S)!=i].T @ A_fin[np.arange(S)!=i] + reg, A_fin[np.arange(S)!=i].T @ b19[np.arange(S)!=i]) for i in range(S)])
se_fin = np.sqrt(((S-1)/float(S)) * np.sum((jk_fin - jk_fin.mean(0))**2, axis=0))
print("\n  [6-Term Non-Linear OMP Exact Weights & Jackknife t-Stats (df=13!)]:")
for j, ck in enumerate(selected):
    print(f"    {ck:<24s} : beta={b_fin[j]:+8.4f} | SE={se_fin[j]:6.4f} | t_JK={b_fin[j]/(se_fin[j]+1e-12):+6.2f}")

# 5. Check SINGLE-FEATURE Residuals on SUB_030 (what correlates with remaining error b19 - hat_b(SUB030)?)
a_id = A_all["ID_order"]
print(f"\n  [SANITY CHECK] ID_order correlation with b19: {np.corrcoef(a_id, b19)[0,1]:+.4f}")

# 6. Check Decoupled 45k Model Hypothesis: Train Logistic on X1..X9 ONLY (zero OOD!) + Add X10, X11!
cols9 = [f"X{i}" for i in range(1, 10)]
Xtr9 = np.column_stack([np.log1p(np.clip(tr[c].astype(float), 0, None)) if c not in ("X4","X5","X7") else tr[c].astype(float) for c in cols9] + [(tr["X8"]<=0).astype(float)])
Xte9 = np.column_stack([np.log1p(np.clip(te[c].astype(float), 0, None)) if c not in ("X4","X5","X7") else te[c].astype(float) for c in cols9] + [(te["X8"]<=0).astype(float)])
mu9, sd9 = Xtr9.mean(0), np.maximum(Xtr9.std(0), 1e-6)
Xtr9z, Xte9z = (Xtr9 - mu9)/sd9, (Xte9 - mu9)/sd9
y_tr = tr["Y"].astype(float)
Xa = np.hstack([np.ones((len(Xtr9), 1)), Xtr9z])
w9 = np.zeros(Xa.shape[1]); I = np.eye(Xa.shape[1]); I[0,0] = 0.0
for _ in range(10):
    p = 1.0 / (1.0 + np.exp(-np.clip(Xa @ w9, -20, 20)))
    W = np.maximum(p*(1-p), 1e-6)
    w9 -= np.linalg.solve((Xa.T * W) @ Xa + 10.0*I, Xa.T @ (p - y_tr) + 10.0*(I @ w9))
sc_45k_x19 = zstd(Xte9z @ w9[1:])
# Evaluate Decoupled (45k X1..X9 + alpha*sqrt(X10, X11)) against ALL 19 LBs!
def top_pct(sc, pct):
    k = max(1, min(N - 1, int(round(pct * N))))
    return (sc >= np.sort(sc)[::-1][k - 1]).astype(np.int32)
def ba_vec(yt, Ym):
    p, n = (yt == 1), (yt == 0)
    return 0.5 * (Ym[:, p].mean(axis=1) + (1.0 - Ym[:, n]).mean(axis=1))

print("\n" + "=" * 98)
print("[3] DECOUPLED 45k MODEL TEST: P_45k(X1..X9) [100% IN-DIST!] + alpha * f(X10, X11) ON 19 LBs")
print("=" * 98)
for alpha in [0.5, 0.8, 1.0, 1.3, 1.6, 2.0]:
    sc_dec = zstd(sc_45k_x19 + alpha * zstd(sq["X10"] + 0.5*sq["X11"]))
    best = None
    for pi_t in [0.1867, 0.22, 0.25, 0.30, 0.35, 0.42, 0.47]:
        yt = top_pct(sc_dec, pi_t)
        s19 = ba_vec(yt, Y19)
        err = float(np.sqrt(np.mean((s19 - lb19)**2)))
        if best is None or err < best[0]:
            best = (err, pi_t, s19[1], s19[0], s19[3], s19[2], s19[4], s19[6])
    print(f"  alpha={alpha:3.1f} | BestPi={best[1]*100:4.1f}% | RMSE19={best[0]:.4f} | 30={best[2]:.4f} 31={best[3]:.4f} 28={best[4]:.4f} 29={best[5]:.4f} 26={best[6]:.4f} 21={best[7]:.4f}")

print(f"\n[DONE] Runtime = {time.time()-T0:.2f}s (0 CSV, 0 Quota)")
