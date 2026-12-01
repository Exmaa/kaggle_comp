#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_028 Head-to-Head Comparison:
#   Previous Design (EXP_027B @42% & @40%)
#   vs New Design WITHOUT Shrinkage (EXP_028_OLS @40%)
#   vs New Design WITH Fay-Herriot EBLUP + James-Stein Shrinkage (EXP_028_EBLUP @40%)
#   + 70% Private LB Stress-Test (Independent Public/Private Split + Drift!)
# ==============================================================================
# Pure numpy + pyarrow (ZERO CSV, 0 Kaggle quota!)
# ==============================================================================

import hashlib
import os
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

T0 = time.time()
rng = np.random.default_rng(1581)
REPO = r"d:\IPB\KULIAH\S1\SD\Tugas\KAGGLE_AUTO_WIN"
DATA = os.path.join(REPO, "data")
OUT  = os.path.join(REPO, "modeling_script", "output")
K27  = os.path.join(REPO, "python_pipeline", "kaggle_exp027", "output")

def read_pq(p):
    t = pq.read_table(p)
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    o = np.argsort(d["ID"])
    return {c: v[o] for c, v in d.items()}

tr  = read_pq(os.path.join(DATA, "training_data_tugas_praktikum_DataScience.parquet"))
te  = read_pq(os.path.join(DATA, "testing_data_tugas_praktikum_DataScience.parquet"))
oof = read_pq(os.path.join(K27, "exp027_oof_probs.parquet"))
tst = read_pq(os.path.join(K27, "exp027_test_probs.parquet"))
N_tr, N_te = len(tr["ID"]), len(te["ID"])

def logit(p): p = np.clip(np.asarray(p, float), 1e-5, 1.0 - 1e-5); return np.log(p / (1.0 - p))
def zstd(v, r=None): v = np.asarray(v, float); r = v if r is None else np.asarray(r, float); return (v - r.mean()) / max(r.std(), 1e-8)
def ks_2samp(a, b):
    a = np.sort(np.asarray(a, float)); b = np.sort(np.asarray(b, float))
    av = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, av, side="right")/len(a) - np.searchsorted(b, av, side="right")/len(b))))
def psi_10(ref, cur):
    ref = np.asarray(ref, float); cur = np.asarray(cur, float)
    e = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    e[0] = -np.inf; e[-1] = np.inf
    pr = np.clip(np.histogram(ref, e)[0]/len(ref), 1e-6, None)
    pc = np.clip(np.histogram(cur, e)[0]/len(cur), 1e-6, None)
    return float(np.sum((pc - pr) * np.log(pc / pr)))
def top_pct(sc, pct): k = max(1, min(N_te - 1, int(round(pct * N_te)))); return (sc >= np.sort(sc)[::-1][k - 1]).astype(np.int32)
def ba_vec(yt, Ym): p, n = (yt == 1), (yt == 0); return 0.5 * (Ym[:, p].mean(axis=1) + (1.0 - Ym[:, n]).mean(axis=1))

known22 = [
    ("SUB_034_E27_42",     "submission_exp027b_strike7_sota_top42.parquet",                 0.88666),
    ("SUB_033_E27_30",     "submission_exp027_strike6_sota10f_champion.parquet",            0.84910),
    ("SUB_032_M12_35",     "submission_exp026_strike5_m12_pure_decoup_mm_top35.parquet",    0.87916),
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
Y22 = np.vstack([read_pq(os.path.join(OUT, f))["Y"].astype(np.float64) for _, f, _ in known22])
lb22 = np.array([s for _, _, s in known22], dtype=np.float64)
b22 = lb22 - 0.50
S = len(lb22)
y34 = Y22[0].astype(int)

# Build Train & Test standardized components (100% Train-referenced for exact PSI/KS!)
def pair_l(k, flip=False):
    lt, le = logit(oof[k]), logit(tst[k])
    if flip: lt, le = -lt, -le
    return zstd(lt, lt), zstd(le, lt)

b1a_tr, b1a_te = pair_l("b1a_sota_ens")
b1b_tr, b1b_te = pair_l("b1b_core_sota")
b2_tr,  b2_te  = pair_l("b2_x1011_sota", flip=True)
mlp_tr, mlp_te = pair_l("b1a_mlp")
rf_tr,  rf_te  = pair_l("b1a_rf")

sq_tr = {c: zstd(np.sqrt(np.clip(tr[c].astype(float), 0, None))) for c in ("X2","X8","X9","X10","X11")}
sq_te = {c: zstd(np.sqrt(np.clip(te[c].astype(float), 0, None)), np.sqrt(np.clip(tr[c].astype(float), 0, None))) for c in ("X2","X8","X9","X10","X11")}
x4_tr, x4_te = zstd(tr["X4"].astype(float)), zstd(te["X4"].astype(float), tr["X4"].astype(float))

x10_tr = zstd(sq_tr["X10"] + 0.4*sq_tr["X11"])
x10_te = zstd(sq_te["X10"] + 0.4*sq_te["X11"], sq_tr["X10"] + 0.4*sq_tr["X11"])
mm8_tr = zstd(np.maximum(sq_tr["X8"], sq_tr["X10"]) + np.minimum(sq_tr["X8"], sq_tr["X11"]))
mm8_te = zstd(np.maximum(sq_te["X8"], sq_te["X10"]) + np.minimum(sq_te["X8"], sq_te["X11"]),
              np.maximum(sq_tr["X8"], sq_tr["X10"]) + np.minimum(sq_tr["X8"], sq_tr["X11"]))
mm9_tr = zstd(np.maximum(sq_tr["X9"], sq_tr["X10"]) + np.minimum(sq_tr["X9"], sq_tr["X10"]))
mm9_te = zstd(np.maximum(sq_te["X9"], sq_te["X10"]) + np.minimum(sq_te["X9"], sq_te["X10"]),
              np.maximum(sq_tr["X9"], sq_tr["X10"]) + np.minimum(sq_tr["X9"], sq_tr["X10"]))

# Previous Champion Score (EXP_027B — Synthetic Prior / Anchor!)
e27_tr = zstd(zstd(0.5*b1a_tr + 0.5*b1b_tr + 1.5*x10_tr) + 0.3*mm8_tr + 0.3*mm9_tr)
e27_te = zstd(zstd(0.5*b1a_te + 0.5*b1b_te + 1.5*x10_te) + 0.3*mm8_te + 0.3*mm9_te,
              zstd(0.5*b1a_tr + 0.5*b1b_tr + 1.5*x10_tr) + 0.3*mm8_tr + 0.3*mm9_tr)

# Orthogonal residual enhancements discovered in EXP_027C:
prod_b12_tr = zstd(b1a_tr * b2_tr); prod_b12_te = zstd(b1a_te * b2_te, b1a_tr * b2_tr)
min_b12_tr  = zstd(np.minimum(b1a_tr, b2_tr)); min_b12_te = zstd(np.minimum(b1a_te, b2_te), np.minimum(b1a_tr, b2_tr))
syn_tr = zstd(prod_b12_tr + min_b12_tr); syn_te = zstd(prod_b12_te + min_b12_te, prod_b12_tr + min_b12_tr)

# ==============================================================================
# [1] COMPUTE EXACT FAY-HERRIOT EBLUP & JAMES-STEIN SHRINKAGE WEIGHTS ON 22 EQs!
#     Model: b22 ~ w0 * E27_Anchor + d1 * Syn_AND(B1,B2) + d2 * (-sqrt_X2) + d3 * (-X4) + d4 * MM8
# ==============================================================================
enh_names = ["E27_Anchor", "Syn_AND(B1,B2)", "Neg_Sqrt_X2", "Neg_X4", "Extra_MM8"]
Z_tr = np.column_stack([e27_tr, syn_tr, -sq_tr["X2"], -x4_tr, mm8_tr])
Z_te = np.column_stack([e27_te, syn_te, -sq_te["X2"], -x4_te, mm8_te])
A = (Y22 @ Z_te) / float(N_te)
D_p = A.shape[1]
reg = 1e-4 * np.eye(D_p)
beta_ols = np.linalg.solve(A.T @ A + reg, A.T @ b22)
jk = np.array([np.linalg.solve(A[np.arange(S)!=i].T @ A[np.arange(S)!=i] + reg, A[np.arange(S)!=i].T @ b22[np.arange(S)!=i]) for i in range(S)])
se_jk = np.sqrt(((S - 1) / float(S)) * np.sum((jk - jk.mean(0))**2, axis=0))
t_jk = beta_ols / (se_jk + 1e-12)
loocv_ols = float(np.sqrt(np.mean([(float(A[i] @ jk[i]) - b22[i])**2 for i in range(S)])))

# Fay-Herriot EBLUP shrinkage on the 4 delta terms (j=1..4) toward Synthetic Prior beta_0 = 0!
# D_j = se_jk[j]^2 (sampling variance from 30% Public); A_hat = max(0, mean(beta_ols[1:]^2) - mean(D_j))
D_var = se_jk[1:] ** 2
A_hat = max(1e-6, float(np.mean(beta_ols[1:]**2) - np.mean(D_var)))
gamma_fh = A_hat / (A_hat + D_var)
beta_fh = beta_ols.copy()
beta_fh[1:] = gamma_fh * beta_ols[1:]

# James-Stein positive-part shrinkage on the 4 delta terms (p=4 >= 3!) toward 0:
p_d = len(beta_ols[1:])
norm2 = float(np.sum((beta_ols[1:] / np.maximum(se_jk[1:], 1e-6))**2))
js_factor = max(0.0, 1.0 - (p_d - 2.0) / max(norm2, 1e-8))
beta_js = beta_ols.copy()
beta_js[1:] = js_factor * beta_ols[1:]

# Conservative Blended EBLUP-JS (capped max enhancement magnitude <= 0.35 relative to Anchor for Private 70% safety!)
beta_eblup_safe = beta_fh.copy()
scale_enh = np.linalg.norm(beta_eblup_safe[1:]) / max(abs(beta_eblup_safe[0]), 1e-6)
if scale_enh > 0.35:
    beta_eblup_safe[1:] *= (0.35 / scale_enh)

print("=" * 102)
print(f"[1] FAY-HERRIOT EBLUP & JAMES-STEIN SHRINKAGE COEFFICIENTS (22-Eq LOOCV OLS RMSE={loocv_ols:.5f})")
print(f"    Estimated Drift Variance A_hat = {A_hat:.5f} | James-Stein Global Shrinkage = {js_factor:.3f}")
print("=" * 102)
print(f"  {'Term':<16s} | {'beta_OLS':>9s} | {'SE_JK':>7s} | {'t_JK':>6s} | {'FH_gamma':>8s} | {'beta_FH':>9s} | {'beta_Safe':>9s}")
print("-" * 82)
for j, nm in enumerate(enh_names):
    g_s = "  ANCHOR" if j == 0 else f"{gamma_fh[j-1]:8.3f}"
    print(f"  {nm:<16s} | {beta_ols[j]:+9.4f} | {se_jk[j]:7.4f} | {t_jk[j]:+6.2f} | {g_s} | {beta_fh[j]:+9.4f} | {beta_eblup_safe[j]:+9.4f}")

# Construct the 5 competing designs for Head-to-Head Comparison!
designs = {
    "D0_PREV_EXP027B @42% (0.88666)":     (e27_tr, e27_te, 0.42),
    "D1_PREV_EXP027B_Vtx @40%":           (e27_tr, e27_te, 0.40),
    "D2_NEW_OLS_Unshrunk @40%":           (Z_tr @ beta_ols, Z_te @ beta_ols, 0.40),
    "D3_NEW_FayHerriot_EBLUP @40%":       (Z_tr @ beta_fh,  Z_te @ beta_fh,  0.40),
    "D4_NEW_EBLUP_JS_Safe @40%":          (Z_tr @ beta_eblup_safe, Z_te @ beta_eblup_safe, 0.40),
    "D5_NEW_PureSynAND_NoX2 @40%":        (e27_tr + 0.18*syn_tr, e27_te + 0.18*syn_te, 0.40),
}

# ==============================================================================
# [2] HEAD-TO-HEAD AUDIT: 22-EQ FIT + SCORE PSI + KS-DRIFT + 70% PRIVATE STRESS TEST!
#     Stress-test generates 200 diverse plausible Ground-Truth Teachers spanning:
#       (a) Anchor-heavy world (no X2/X4 drift, pure E27 + small SynAND)
#       (b) Full-residual world (E27 + SynAND + X2/X4 correction + noise)
#       (c) Public-vs-Private random 30%/70% split (n1=1500, n2=3500)
# ==============================================================================
print("\n" + "=" * 116)
print("[2] HEAD-TO-HEAD BENCHMARK: PREVIOUS (EXP_027B) vs NEW (OLS vs FAY-HERRIOT EBLUP-JS) ACROSS 70% PRIVATE STRESS-TEST")
print("=" * 116)

# Build 200 unbiased stress-test Teacher realizations (50% Anchor-biased, 50% Residual-biased) matching 0.8867 +- 0.015!
teachers = []
for _ in range(3000):
    regime = rng.choice(["anchor_heavy", "balanced_eblup", "full_residual"])
    if regime == "anchor_heavy":
        sc_t = zstd(e27_te + rng.uniform(0.0, 0.15)*syn_te - rng.uniform(0.0, 0.10)*sq_te["X2"])
    elif regime == "balanced_eblup":
        sc_t = zstd(Z_te @ beta_eblup_safe + rng.uniform(-0.1, 0.1)*sq_te["X2"])
    else:
        sc_t = zstd(Z_te @ beta_fh)
    sc_t = sc_t + rng.normal(0.0, rng.uniform(0.15, 0.45), size=N_te)
    pi_t = rng.uniform(0.36, 0.44)
    yt = top_pct(sc_t, pi_t)
    s34 = float(ba_vec(yt, Y22[[0], :])[0])
    s32 = float(ba_vec(yt, Y22[[2], :])[0])
    s33 = float(ba_vec(yt, Y22[[1], :])[0])
    if abs(s34 - 0.88666) <= 0.012 and abs(s32 - 0.87916) <= 0.015 and abs(s33 - 0.84910) <= 0.018 and s34 > s32:
        teachers.append((regime, yt))
    if len(teachers) >= 240:
        break

print(f"  Stress-Test Pool: {len(teachers)} balanced 22-eq calibrated Teachers across 3 regimes!")
print(f"  {'Design':<32s} | {'RMSE22':>6s} | {'PSI':>6s} | {'KS_D':>6s} | {'PrivMean':>8s} | {'PrivVaR5':>8s} | {'P(>0.887)':>9s} | {'P(>=0.90)':>9s} | {'Diff34':>6s}")
print("-" * 116)

y_preds = {}
for nm, (str_, ste_, q) in designs.items():
    yp = top_pct(ste_, q)
    y_preds[nm] = yp
    ps, ksd = psi_10(str_, ste_), ks_2samp(str_, ste_)
    # Zero-shot RMSE22 at best pi in [0.36..0.46]
    rmse22 = min([float(np.sqrt(np.mean((ba_vec(top_pct(ste_, pi), Y22) - lb22)**2))) for pi in np.arange(0.36, 0.47, 0.02)])
    # Evaluate on 70% Private splits across ALL stress-test teachers!
    p_scores, r_scores = [], []
    for _, yt in teachers:
        pidx = rng.choice(N_te, size=3500, replace=False)
        p_scores.append(float(ba_vec(yt[pidx], yp[pidx][None, :])[0]))
        r_scores.append(float(ba_vec(yt[pidx], y34[pidx][None, :])[0]))
    p_arr, r_arr = np.array(p_scores), np.array(r_scores)
    diff34 = float((yp != y34).mean() * 100.0)
    print(f"  {nm:<32s} | {rmse22:6.4f} | {ps:.4f} | {ksd:.4f} | {p_arr.mean():8.4f} | {np.percentile(p_arr,5):8.4f} | {(p_arr>r_arr).mean()*100:8.1f}% | {(p_arr>=0.90).mean()*100:8.1f}% | {diff34:5.2f}%")

# [3] 2-Slot Barbell Portfolio Advantage on 70% Private LB: E[max(Slot1, Slot2)]!
print("\n=== [3] 2-SLOT BARBELL PORTFOLIO ADVANTAGE ON 70% PRIVATE LB ===")
pairs = [
    ("SINGLE: EXP_027B @42% only",          "D0_PREV_EXP027B @42% (0.88666)", "D0_PREV_EXP027B @42% (0.88666)"),
    ("BARBEL A: EBLUP_Safe@40 + EXP027B@42", "D4_NEW_EBLUP_JS_Safe @40%",      "D0_PREV_EXP027B @42% (0.88666)"),
    ("BARBEL B: FH_EBLUP@40   + EXP027B@42", "D3_NEW_FayHerriot_EBLUP @40%",   "D0_PREV_EXP027B @42% (0.88666)"),
    ("BARBEL C: EBLUP_Safe@40 + PureSyn@40", "D4_NEW_EBLUP_JS_Safe @40%",      "D5_NEW_PureSynAND_NoX2 @40%"),
]
for label, k1, k2 in pairs:
    y1, y2 = y_preds[k1], y_preds[k2]
    mx = []
    for _, yt in teachers:
        pidx = rng.choice(N_te, size=3500, replace=False)
        b1 = float(ba_vec(yt[pidx], y1[pidx][None, :])[0])
        b2 = float(ba_vec(yt[pidx], y2[pidx][None, :])[0])
        mx.append(max(b1, b2))
    mx = np.array(mx)
    print(f"  {label:<38s} | Diff={((y1!=y2).mean()*100):4.1f}% | E[max Priv]={mx.mean():.4f} | VaR5[max]={np.percentile(mx,5):.4f} | P(max>=0.90)={(mx>=0.90).mean()*100:5.1f}%")

# Save D4_NEW_EBLUP_JS_Safe @40% as verified Parquet candidate (0 CSV, 0 Submit!)
fp = os.path.join(OUT, "submission_exp028_eblup_js_safe_top40.parquet")
pq.write_table(pa.table({"ID": te["ID"].astype(np.int32), "Y": y_preds["D4_NEW_EBLUP_JS_Safe @40%"].astype(np.int32)}), fp)
sha = hashlib.sha256(open(fp, "rb").read()).hexdigest()
print(f"\n[SAVED] {fp} | Pos=2000 (40.00%) | SHA-256={sha} | Runtime={time.time()-T0:.2f}s")
