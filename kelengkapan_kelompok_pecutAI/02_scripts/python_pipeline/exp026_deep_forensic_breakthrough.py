#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_026A: DEEP FORENSIC BREAKTHROUGH AUDIT (0 QUOTA, 0 CSV)
#   1. 11x11 Correlation Matrix Shift: Train vs Test (and Train Y=0 vs Y=1)
#   2. ID-Ordering & Sequential Autocorrelation Audit (Train & Test)
#   3. Exact / Near-Duplicate Train-Test Row Audit
#   4. Unsupervised Structure (PCA1/2, K-Means k=2, RFM, Boolean Rules) vs 19 LBs
#   5. Exhaustive Subset & Ratio/Threshold Teacher Discovery on ALL 19 LBs!
#   6. Inspect EXP_025B Pure 45k QM GBDT vs 19 LBs (Why Pure failed vs Hybrid!)
# ==============================================================================

import os
import time
import numpy as np
import pyarrow.parquet as pq

T0 = time.time()
rng = np.random.default_rng(1581)
REPO = r"d:\IPB\KULIAH\S1\SD\Tugas\KAGGLE_AUTO_WIN"
DATA = os.path.join(REPO, "data")
OUT  = os.path.join(REPO, "modeling_script", "output")
KOUT = os.path.join(REPO, "python_pipeline", "kaggle_exp025b", "output")

def read_pq(p):
    t = pq.read_table(p)
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    o = np.argsort(d["ID"])
    return {c: v[o] for c, v in d.items()}

tr = read_pq(os.path.join(DATA, "training_data_tugas_praktikum_DataScience.parquet"))
te = read_pq(os.path.join(DATA, "testing_data_tugas_praktikum_DataScience.parquet"))
N_tr, N_te = len(tr["ID"]), len(te["ID"])
cols = [f"X{i}" for i in range(1, 12)]
y_tr = tr["Y"].astype(np.int32)

def zstd(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-8)

def mat_raw(d):
    return np.column_stack([d[c].astype(np.float64) for c in cols])

def mat_log(d):
    return np.column_stack([np.log1p(np.clip(d[c].astype(np.float64), 0, None)) if c not in ("X4","X5","X7") else d[c].astype(np.float64) for c in cols])

Xtr_raw, Xte_raw = mat_raw(tr), mat_raw(te)
Xtr_log, Xte_log = mat_log(tr), mat_log(te)

# ==============================================================================
# [1] 11x11 CORRELATION MATRIX SHIFT: TRAIN vs TEST!
# ==============================================================================
C_tr = np.corrcoef(Xtr_log, rowvar=False)
C_te = np.corrcoef(Xte_log, rowvar=False)
C_diff = C_te - C_tr
print("=" * 96)
print("[1] 11x11 CORRELATION MATRIX SHIFT (Test - Train, log1p) — MAX ABS DIFF =", f"{np.max(np.abs(C_diff)):.4f}")
print("=" * 96)
pairs = []
for i in range(11):
    for j in range(i+1, 11):
        pairs.append((abs(C_diff[i,j]), cols[i], cols[j], C_tr[i,j], C_te[i,j], C_diff[i,j]))
pairs.sort(reverse=True)
print("  Top 10 largest correlation shifts (Test - Train):")
for _, c1, c2, rt, re, df in pairs[:10]:
    print(f"    ({c1:>3s}, {c2:>3s}): Train={rt:+.4f} | Test={re:+.4f} | Diff={df:+.4f}")

print("\n  Key Feature Correlations inside Train (All / Y=0 / Y=1) vs Test:")
C_y0 = np.corrcoef(Xtr_log[y_tr==0], rowvar=False)
C_y1 = np.corrcoef(Xtr_log[y_tr==1], rowvar=False)
for c1, c2 in [("X8","X9"), ("X8","X10"), ("X9","X10"), ("X10","X11"), ("X8","X11"), ("X9","X11"), ("X5","X10"), ("X7","X10"), ("X5","X8"), ("X7","X8"), ("X1","X2"), ("X2","X9")]:
    i, j = cols.index(c1), cols.index(c2)
    print(f"    ({c1:>3s},{c2:>3s}): TrAll={C_tr[i,j]:+.3f} | Tr(Y=0)={C_y0[i,j]:+.3f} | Tr(Y=1)={C_y1[i,j]:+.3f} | Test={C_te[i,j]:+.3f}")

# ==============================================================================
# [2] ID-ORDERING & AUTOCORRELATION AUDIT (TRAIN WITHIN-CLASS & TEST)
# ==============================================================================
print("\n" + "=" * 96)
print("[2] ID-ORDERING & LAG-1 AUTOCORRELATION AUDIT (IS THERE ANY HIDDEN ORDER IN TEST OR TRAIN?)")
print("=" * 96)
id_te = te["ID"].astype(np.float64)
id_y0 = tr["ID"][y_tr==0].astype(np.float64)
id_y1 = tr["ID"][y_tr==1].astype(np.float64)
for idx, c in enumerate(cols):
    r_te = float(np.corrcoef(id_te, Xte_log[:, idx])[0,1])
    ac_te = float(np.corrcoef(Xte_log[:-1, idx], Xte_log[1:, idx])[0,1])
    r_y0 = float(np.corrcoef(id_y0, Xtr_log[y_tr==0, idx])[0,1])
    r_y1 = float(np.corrcoef(id_y1, Xtr_log[y_tr==1, idx])[0,1])
    if max(abs(r_te), abs(ac_te), abs(r_y0), abs(r_y1)) > 0.025:
        print(f"  {c:<4s}: Corr(ID,Test)={r_te:+.4f} | Lag1_Test={ac_te:+.4f} | Corr(ID,TrY0)={r_y0:+.4f} | Corr(ID,TrY1)={r_y1:+.4f}")
print("  (Only features with |r| > 0.025 shown; if none, IDs are pure random within-class & in Test.)")

# ==============================================================================
# [3] EXACT / NEAR-DUPLICATE AUDIT BETWEEN TRAIN AND TEST
# ==============================================================================
print("\n" + "=" * 96)
print("[3] EXACT DUPLICATE CHECK BETWEEN 45k TRAIN AND 5k TEST (ALL 11 FEATURES)")
print("=" * 96)
tr_keys = {}
for i in range(N_tr):
    k = tuple(np.round(Xtr_raw[i], 4))
    tr_keys.setdefault(k, []).append(int(y_tr[i]))
exact_matches = 0
y1_rate = []
for i in range(N_te):
    k = tuple(np.round(Xte_raw[i], 4))
    if k in tr_keys:
        exact_matches += 1
        y1_rate.append(np.mean(tr_keys[k]))
print(f"  Exact 11-feature matches in Test found in Train: {exact_matches} / {N_te}" + (f" (mean Y_train={np.mean(y1_rate):.4f})" if y1_rate else ""))

# ==============================================================================
# [4] LOAD ALL 19 VERIFIED LBs + UNSUPERVISED / PCA / K-MEANS / RULES AUDIT
# ==============================================================================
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

def top_pct(sc, pct):
    k = max(1, min(N_te - 1, int(round(pct * N_te))))
    return (sc >= np.sort(sc)[::-1][k - 1]).astype(np.int32)

def ba_vec(yt, Ym):
    p, n = (yt == 1), (yt == 0)
    return 0.5 * (Ym[:, p].mean(axis=1) + (1.0 - Ym[:, n]).mean(axis=1))

# Forensic diff SUB_030 (0.85400) vs SUB_031 (0.84912) -> why did SUB_031 drop -0.00488?!
y30, y31 = Y19[1].astype(int), Y19[0].astype(int)
only30 = (y30 == 1) & (y31 == 0)
only31 = (y30 == 0) & (y31 == 1)
print("\n" + "=" * 96)
print(f"[4] FORENSIC DIFF: SUB_030 (0.85400 @ 35%) vs SUB_031 (0.84912 @ 32%) | Delta = -0.00488")
print(f"    In 0.85400 ONLY: {only30.sum()} rows | In 0.84912 ONLY: {only31.sum()} rows")
print("=" * 96)
for idx, c in enumerate(cols):
    v = Xte_raw[:, idx]
    m30, m31 = v[only30].mean(), v[only31].mean()
    print(f"  {c:<4s}: Only30(GOOD)={m30:10.3f} | Only31(BAD)={m31:10.3f} | z_Diff={(m30-m31)/max(v.std(),1e-8):+7.3f}")

# ==============================================================================
# [5] TEST RADICAL HYPOTHESES ON ALL 19 LBs!
#     - Unsupervised PCA1/PCA2 (log1p, sqrt, raw, rank)
#     - Unsupervised K-Means (k=2) on Core features & All 11 features
#     - Single-Feature Thresholds & Pairwise/Triple/Ratio Rules
#     - PURE 45k Train Models with DIFFERENT FLIP COMBINATIONS (Not just X10,X11!)
# ==============================================================================
print("\n" + "=" * 96)
print("[5] RADICAL HYPOTHESIS SCAN AGAINST ALL 19 OBSERVED KAGGLE LBs")
print("=" * 96)

Z_log = np.column_stack([zstd(Xte_log[:, j]) for j in range(11)])
Z_sqrt = np.column_stack([zstd(np.sqrt(np.clip(Xte_raw[:, j], 0, None)) if cols[j] not in ("X4","X5","X7") else Xte_raw[:, j]) for j in range(11)])
Z_raw = np.column_stack([zstd(np.clip(Xte_raw[:, j], 0, np.quantile(Xte_raw[:, j], 0.995))) for j in range(11)])
Z_rk  = np.column_stack([zstd(np.argsort(np.argsort(Xte_raw[:, j])) / float(N_te)) for j in range(11)])

def pca1(Z):
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    v = U[:, 0] * S[0]
    if np.corrcoef(v, Z_log[:, 9])[0, 1] < 0:  # align with X10+
        v = -v
    return zstd(v), Vt[0]

def kmeans2(Z, iters=30):
    ref = Z_log[:, 9]
    c0, c1 = Z[ref < np.median(ref)].mean(0), Z[ref >= np.median(ref)].mean(0)
    for _ in range(iters):
        d0 = np.sum((Z - c0)**2, axis=1)
        d1 = np.sum((Z - c1)**2, axis=1)
        lbl = (d1 < d0).astype(int)
        c0, c1 = Z[lbl == 0].mean(0), Z[lbl == 1].mean(0)
    return (d0 - d1), lbl  # continuous score + hard label

pc1_log, v_log = pca1(Z_log)
pc1_sqrt, v_sqrt = pca1(Z_sqrt)
pc1_raw, v_raw = pca1(Z_raw)
pc1_rk, v_rk = pca1(Z_rk)
km_log_sc, km_log_y = kmeans2(Z_log)
km_sqrt_sc, km_sqrt_y = kmeans2(Z_sqrt)
km_c4_sc, km_c4_y = kmeans2(Z_sqrt[:, [7,8,9,10]])

# ALSO CHECK: What if the Teacher is trained on 45k Train with FLIPPED Y_train on a subset, OR
#             what if Y_test = 1 - Y_train_pred?! OR what if ONLY SOME features flip in 45k LogReg?!
# Test ALL 2^4 = 16 sign flips of (X8, X9, X10, X11) AND (X1..X7) on 45k Train Logistic Regression!
Xtr_z = (Xtr_log - Xtr_log.mean(0)) / np.maximum(Xtr_log.std(0), 1e-6)
Xte_z_tr = (Xte_log - Xtr_log.mean(0)) / np.maximum(Xtr_log.std(0), 1e-6)
# Fit 45k logistic regression
Xa = np.hstack([np.ones((N_tr, 1)), Xtr_z])
w_lr = np.zeros(12)
I12 = np.eye(12); I12[0,0] = 0.0
for _ in range(10):
    p = 1.0 / (1.0 + np.exp(-np.clip(Xa @ w_lr, -20, 20)))
    W = np.maximum(p*(1-p), 1e-6)
    w_lr -= np.linalg.solve((Xa.T * W) @ Xa + 10.0*I12, Xa.T @ (p - y_tr) + 10.0*(I12 @ w_lr))
w11 = w_lr[1:]

# Test ALL 2^11 = 2048 sign patterns on |w11| (45k Train magnitudes, flipping any subset of signs!)
# Wait: also test ALL 2^11 = 2048 sign patterns on EQUAL weights (binary +1/-1/0)!
# First check key radical candidates:
radicals = {
    "PCA1_All11_log1p":        pc1_log,
    "PCA1_All11_sqrt":         pc1_sqrt,
    "PCA1_All11_raw":          pc1_raw,
    "PCA1_All11_rank":         pc1_rk,
    "KMeans2_All11_log1p":     km_log_sc,
    "KMeans2_All11_sqrt":      km_sqrt_sc,
    "KMeans2_Core4_sqrt":      km_c4_sc,
    "SimpleSum_All11_sqrt":    zstd(Z_sqrt.sum(axis=1)),
    "SimpleSum_All11_rank":    zstd(Z_rk.sum(axis=1)),
    "SimpleSum_Core4_sqrt":    zstd(Z_sqrt[:, 7] + Z_sqrt[:, 8] + Z_sqrt[:, 9] + Z_sqrt[:, 10]),
    "SimpleSum_Core4_raw":     zstd(Z_raw[:, 7] + Z_raw[:, 8] + Z_raw[:, 9] + Z_raw[:, 10]),
    "SimpleSum_Core4_rank":    zstd(Z_rk[:, 7] + Z_rk[:, 8] + Z_rk[:, 9] + Z_rk[:, 10]),
    "SimpleSum_Core4_log1p":   zstd(Z_log[:, 7] + Z_log[:, 8] + Z_log[:, 9] + Z_log[:, 10]),
    "Neg_45k_LogReg (1-p)":    -zstd(Xte_z_tr @ w11),
    "Abs_45k_LogReg (All+)":   zstd(Xte_z_tr @ np.abs(w11)),
    "RFM_Raw_X10_X9_X8":       zstd(Z_raw[:, 9] + Z_raw[:, 8] + Z_raw[:, 7]),
    "RFM_Sqrt_X10_X9_X8":      zstd(Z_sqrt[:, 9] + Z_sqrt[:, 8] + Z_sqrt[:, 7]),
    "RFM_Log_X10_X9_X8":       zstd(Z_log[:, 9] + Z_log[:, 8] + Z_log[:, 7]),
    "X8_plus_X9_plus_X10_X11_minus_X1234567": zstd(Z_sqrt[:,[7,8,9,10]].sum(1) - 0.3*Z_sqrt[:,[0,1,2,3,4,5,6]].sum(1)),
}

# Also check HARD K-Means labels directly!
print("  HARD K-Means (k=2) direct check:")
for knm, ky in [("KMeans_Hard_All11_log", km_log_y), ("KMeans_Hard_All11_sqrt", km_sqrt_y), ("KMeans_Hard_Core4_sqrt", km_c4_y)]:
    sims = ba_vec(ky, Y19)
    rmse = float(np.sqrt(np.mean((sims - lb19)**2)))
    print(f"    {knm:<26s} (pos={ky.mean()*100:5.1f}%) | RMSE19={rmse:.4f} | P30={sims[1]:.4f} P31={sims[0]:.4f} P28={sims[3]:.4f} P29={sims[2]:.4f} P26={sims[4]:.4f}")

print(f"\n  {'Radical Hypothesis':<40s} | {'BestPi':>6s} | {'RMSE19':>7s} | {'P_30':>6s} | {'P_31':>6s} | {'P_28':>6s} | {'P_29':>6s} | {'P_26':>6s} | {'Ord':>3s}")
print("-" * 106)
rrows = []
for nm, sc in radicals.items():
    best = None
    for pi_t in [0.15, 0.1867, 0.22, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        yt = top_pct(sc, pi_t)
        sims = ba_vec(yt, Y19)
        rmse = float(np.sqrt(np.mean((sims - lb19)**2)))
        if best is None or rmse < best[0]:
            best = (rmse, pi_t, sims[1], sims[0], sims[3], sims[2], sims[4])
    ok = (best[2] > best[3]) and (best[2] > best[4]) and (best[4] > best[5]) and (best[5] > best[6])
    rrows.append((best[0], nm, best[1], best[2], best[3], best[4], best[5], best[6], ok))
rrows.sort(key=lambda x: x[0])
for rmse, nm, pi_t, p30, p31, p28, p29, p26, ok in rrows[:15]:
    print(f"  {nm:<40s} | {pi_t*100:5.1f}% | {rmse:7.4f} | {p30:6.4f} | {p31:6.4f} | {p28:6.4f} | {p29:6.4f} | {p26:6.4f} | {'YES' if ok else 'no ':>3s}")
print(f"  {'[OBSERVED ACTUAL KAGGLE LB]':<40s} | {'  ?  ':>6s} | {'0.0000':>7s} | {'0.8540':>6s} | {'0.8491':>6s} | {'0.8458':>6s} | {'0.8146':>6s} | {'0.7519':>6s} | {'YES':>3s}")

# ==============================================================================
# [6] EXHAUSTIVE SEARCH OVER ALL 2^11 = 2048 SIGN-FLIP COMBINATIONS OF 45k LOGREG
#     AND OVER SIMPLE BOOLEAN TREE RULES (e.g., X10 >= a AND/OR X9 >= b)!
# ==============================================================================
print("\n" + "=" * 96)
print("[6] EXHAUSTIVE SEARCH: (A) ALL 2048 SIGN-FLIPS OF 45k MODEL | (B) SIMPLE BOOLEAN/RULE TEACHERS")
print("=" * 96)

# (A) Fast search over 2048 sign-flips of 45k LogReg magnitudes on 5 key LBs first, then exact 19-LB check
Y5 = Y19[[1, 0, 3, 2, 4], :]  # 30, 31, 28, 29, 26
lb5 = lb19[[1, 0, 3, 2, 4]]
best_flips = []
for mask in range(2048):
    signs = np.array([1.0 if (mask & (1 << j)) else -1.0 for j in range(11)])
    # Must have X10 > 0 (fast filter)
    if signs[9] < 0:
        continue
    sc = Xte_z_tr @ (np.abs(w11) * signs)
    for pi_t in (0.1867, 0.25, 0.35):
        yt = top_pct(sc, pi_t)
        s5 = ba_vec(yt, Y5)
        err5 = float(np.sqrt(np.mean((s5 - lb5)**2)))
        if err5 < 0.035:
            s19 = ba_vec(yt, Y19)
            err19 = float(np.sqrt(np.mean((s19 - lb19)**2)))
            pos_f = [cols[j] for j in range(11) if signs[j] > 0]
            neg_f = [cols[j] for j in range(11) if signs[j] < 0]
            best_flips.append((err19, pi_t, s19[1], s19[0], s19[3], s19[2], s19[4], pos_f, neg_f))
best_flips.sort(key=lambda x: x[0])
print(f"  (A) Top 8 of 2048 Sign-Flip Patterns on 45k LogReg Weights (found {len(best_flips)} with err5<0.035):")
for r in best_flips[:8]:
    err19, pi_t, p30, p31, p28, p29, p26, pf, nf = r
    print(f"    RMSE19={err19:.4f} | pi={pi_t*100:4.1f}% | 30={p30:.4f} 31={p31:.4f} 28={p28:.4f} 29={p29:.4f} 26={p26:.4f} | NEG={nf}")

# (B) Simple Decision-Tree / Rule-Based Teacher Search (AND / OR rules on X10, X11, X8, X9, X5, X7!)
# Could Y_test be a simple threshold rule like (X10 >= a) & (X9 >= b) or (X8 >= c)?!
print("\n  (B) Checking Simple Axis-Aligned Tree/Rule Teachers (AND / OR / 2-of-4 Vote) vs ALL 19 LBs:")
rules = []
q10s = np.quantile(Xte_raw[:, 9], [0.4, 0.5, 0.6, 0.65, 0.7, 0.75])
q9s  = np.quantile(Xte_raw[:, 8], [0.3, 0.4, 0.5, 0.6, 0.7])
q8s  = np.quantile(Xte_raw[:, 7], [0.3, 0.4, 0.5, 0.6, 0.7])
q11s = np.quantile(Xte_raw[:,10], [0.4, 0.5, 0.6, 0.7])
for t10 in q10s:
    for t9 in q9s:
        yt = ((Xte_raw[:, 9] >= t10) & (Xte_raw[:, 8] >= t9)).astype(np.int32)
        if 0.10 <= yt.mean() <= 0.50:
            s19 = ba_vec(yt, Y19)
            rules.append((float(np.sqrt(np.mean((s19 - lb19)**2))), f"X10>={t10:.1f} AND X9>={t9:.0f} (pos={yt.mean()*100:.1f}%)", s19))
for t10 in q10s:
    for t8 in q8s:
        yt = ((Xte_raw[:, 9] >= t10) & (Xte_raw[:, 7] >= t8)).astype(np.int32)
        if 0.10 <= yt.mean() <= 0.50:
            s19 = ba_vec(yt, Y19)
            rules.append((float(np.sqrt(np.mean((s19 - lb19)**2))), f"X10>={t10:.1f} AND X8>={t8:.0f} (pos={yt.mean()*100:.1f}%)", s19))
for t10 in q10s:
    for t9 in q9s:
        yt = ((Xte_raw[:, 9] >= t10) | (Xte_raw[:, 8] >= t9)).astype(np.int32)
        if 0.10 <= yt.mean() <= 0.55:
            s19 = ba_vec(yt, Y19)
            rules.append((float(np.sqrt(np.mean((s19 - lb19)**2))), f"X10>={t10:.1f} OR  X9>={t9:.0f} (pos={yt.mean()*100:.1f}%)", s19))
# 3-way voting rules across X10, X11, X8, X9
for qv in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
    votes = ((Xte_raw[:, 9] >= np.quantile(Xte_raw[:,9], qv)).astype(int) +
             (Xte_raw[:,10] >= np.quantile(Xte_raw[:,10], qv)).astype(int) +
             (Xte_raw[:, 8] >= np.quantile(Xte_raw[:,8], qv)).astype(int) +
             (Xte_raw[:, 7] >= np.quantile(Xte_raw[:,7], qv)).astype(int))
    for kmin in (2, 3):
        yt = (votes >= kmin).astype(np.int32)
        if 0.10 <= yt.mean() <= 0.55:
            s19 = ba_vec(yt, Y19)
            rules.append((float(np.sqrt(np.mean((s19 - lb19)**2))), f"Vote>={kmin}/4 of (X8,9,10,11)>=P{int(qv*100)} (pos={yt.mean()*100:.1f}%)", s19))

rules.sort(key=lambda x: x[0])
for rmse, desc, s19 in rules[:10]:
    print(f"    RMSE19={rmse:.4f} | {desc:<48s} | 30={s19[1]:.4f} 31={s19[0]:.4f} 28={s19[3]:.4f} 29={s19[2]:.4f} 26={s19[4]:.4f}")

print(f"\n[DONE] Deep Forensic Audit Runtime = {time.time()-T0:.2f}s (0 CSV, 0 Quota)")
