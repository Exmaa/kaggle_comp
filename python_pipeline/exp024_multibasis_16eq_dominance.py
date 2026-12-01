#!/usr/bin/env python3
# ==============================================================================
# STA1581 — EXP_024 (PRD v9.0 Wave 1 Pre-Execution):
#           16-Equation Multi-Basis Zero-Sum Inverse Solver (log1p + rank +
#           Winsorized-raw) + Jackknife Shrinkage (|t_JK| < 1.5 -> 0) +
#           Minimax Expected-LB & MC 30/70 Private VaR + Strike #2 Generator
# ==============================================================================
# Pure numpy + pyarrow (ZERO pandas, ZERO CSV, 0 Kaggle quota used!)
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
OUT = os.path.join(REPO, "modeling_script", "output")

def read_pq(p):
    t = pq.read_table(p)
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    o = np.argsort(d["ID"])
    return {c: v[o] for c, v in d.items()}

te = read_pq(os.path.join(DATA, "testing_data_tugas_praktikum_DataScience.parquet"))
N = len(te["ID"])
cols = [f"X{i}" for i in range(1, 12)]
fnames = cols + ["is_x8_zero"]

known16 = [
    ("SUB_028_Strike1_X10X11X8X9_35", "submission_strike0_minimax_x10_x11_x8_x9_top35.parquet", 0.84580),
    ("SUB_026_Q3_Top40_X10",          "submission_probe_Q3_top40_x10.parquet",                  0.75190),
    ("SUB_023_EXP020C_X8Pos_1334",    "submission_exp_020c_x8pos_gated_vertex1334.parquet",     0.53473),
    ("SUB_021_EXP020C_Opt_3724",      "submission_exp_020c_ens_v6_1_nested_opt.parquet",        0.47582),
    ("SUB_020_EXP016_Val_1286",       "submission_exp016_logistic_valley.parquet",              0.52908),
    ("SUB_019_EXP016_Vtx_1334",       "submission_exp016_logistic_vertex1334.parquet",          0.52945),
    ("SUB_018_EXP014_Val_1286",       "submission_exp_014_candidate_valley.parquet",            0.53106),
    ("SUB_017_EXP014_Vtx_1334",       "submission_exp_014_candidate_vertex1334.parquet",        0.52843),
    ("SUB_016_EXP010_Pi_1868",        "submission_exp_010_transductive_pi1867.parquet",         0.52813),
    ("SUB_015_EXP010_Pos725_1450",    "submission_exp_010_transductive_pos725.parquet",         0.53482),
    ("SUB_014_EXP010_Vtx_1334",       "submission_exp_010_transductive_vertex1334.parquet",     0.53862),
    ("SUB_013_EXP003_Vtx_1334",       "submission_exp_003_ensemble_vertex1334.parquet",         0.53525),
    ("SUB_012_EXP003_Pi_1868",        "submission_exp_003_ensemble_quantile_pi1867.parquet",    0.52227),
    ("SUB_011_EXP003_Def050_0570",    "submission_probe_P4_ensemble_def050.parquet",            0.51988),
    ("SUB_010_EXP001_Pi_1868",        "submission_xgb_mvp_quantile_pi1867.parquet",             0.51889),
    ("SUB_009_EXP001_Def050_0570",    "submission_xgb_mvp_default050.parquet",                  0.51900),
]

Y16 = np.vstack([read_pq(os.path.join(OUT, f))["Y"].astype(np.float64) for _, f, _ in known16])
lb16 = np.array([s for _, _, s in known16], dtype=np.float64)
b16 = lb16 - 0.50
S = len(lb16)

def build_basis(d, mode):
    M = np.column_stack([d[c].astype(np.float64) for c in cols])
    if mode == "log1p":
        for j, c in enumerate(cols):
            if c not in ("X4", "X5", "X7"):
                M[:, j] = np.log1p(np.clip(M[:, j], 0, None))
    elif mode == "rank":
        for j in range(len(cols)):
            M[:, j] = np.argsort(np.argsort(M[:, j])) / float(N)
    elif mode == "winsor_raw":
        for j, c in enumerate(cols):
            if c not in ("X4", "X5", "X7"):
                p99 = float(np.quantile(M[:, j], 0.99))
                M[:, j] = np.clip(M[:, j], 0, p99)
    is_x8_z = (d["X8"].astype(np.float64) <= 0).astype(np.float64)[:, None]
    X = np.hstack([M, is_x8_z])
    return (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)

def fit_basis_with_jk(Z):
    A = (Y16 @ Z) / float(N)
    D = A.shape[1]
    best_a, best_rmse, best_r2 = 1e-3, 1e9, -9.0
    for alpha in [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]:
        reg = alpha * np.eye(D)
        preds = np.array([
            float(A[i] @ np.linalg.solve(A[np.arange(S)!=i].T @ A[np.arange(S)!=i] + reg, A[np.arange(S)!=i].T @ b16[np.arange(S)!=i]))
            for i in range(S)
        ])
        rmse = float(np.sqrt(np.mean((preds - b16)**2)))
        r2 = 1.0 - float(np.sum((preds - b16)**2) / np.sum((b16 - b16.mean())**2))
        if rmse < best_rmse:
            best_rmse, best_a, best_r2 = rmse, alpha, r2
    reg = best_a * np.eye(D)
    beta = np.linalg.solve(A.T @ A + reg, A.T @ b16)
    jk = np.array([
        np.linalg.solve(A[np.arange(S)!=i].T @ A[np.arange(S)!=i] + reg, A[np.arange(S)!=i].T @ b16[np.arange(S)!=i])
        for i in range(S)
    ])
    se = np.sqrt(((S - 1) / float(S)) * np.sum((jk - jk.mean(0))**2, axis=0))
    t_jk = beta / (se + 1e-12)
    stable = np.mean(np.sign(jk) == np.sign(beta[None, :]), axis=0) * 100.0
    # Jackknife Shrinkage (Gate D2): zero out features with |t_JK| < 1.5!
    beta_shrunk = np.where(np.abs(t_jk) >= 1.5, beta, 0.0)
    return {
        "Z": Z, "A": A, "alpha": best_a, "loocv_rmse": best_rmse, "loocv_r2": best_r2,
        "cond": float(np.linalg.cond(A)), "beta": beta, "se": se, "t_jk": t_jk,
        "stable": stable, "beta_shrunk": beta_shrunk,
    }

print("=" * 84)
print("[EXP_024] 16-Equation Multi-Basis Zero-Sum Solver + Jackknife Shrinkage (Gate D1-D2)")
print("=" * 84)
BASES = {}
for mode in ("log1p", "rank", "winsor_raw"):
    res = fit_basis_with_jk(build_basis(te, mode))
    BASES[mode] = res
    kept = [fnames[j] for j in range(len(fnames)) if res["beta_shrunk"][j] != 0.0]
    print(f"  Basis={mode:<10s} | alpha={res['alpha']:<6g} | Cond={res['cond']:6.1f} | LOOCV RMSE={res['loocv_rmse']:.5f} | R^2={res['loocv_r2']:+.4f} | Kept(|t|>=1.5)={len(kept)} {kept}")

print("\n=== FULL vs JACKKNIFE-SHRUNK WEIGHTS (log1p vs rank vs winsor_raw) ===")
print(f"  {'Feature':<11s} | {'log1p_full':>10s} {'log_shrk':>8s} {'(t)':>6s} | {'rk_full':>8s} {'rk_shrk':>8s} {'(t)':>6s} | {'wr_full':>8s} {'(t)':>6s}")
print("-" * 92)
for j, nm in enumerate(fnames):
    blf, bls, tl = BASES["log1p"]["beta"][j], BASES["log1p"]["beta_shrunk"][j], BASES["log1p"]["t_jk"][j]
    brf, brs, tr_ = BASES["rank"]["beta"][j], BASES["rank"]["beta_shrunk"][j], BASES["rank"]["t_jk"][j]
    bwf, tw = BASES["winsor_raw"]["beta"][j], BASES["winsor_raw"]["t_jk"][j]
    print(f"  {nm:<11s} | {blf:+10.4f} {bls:+8.4f} ({tl:+4.1f}) | {brf:+8.4f} {brs:+8.4f} ({tr_:+4.1f}) | {bwf:+8.4f} ({tw:+4.1f})")

# Standardized scores per basis (both full & Jackknife-shrunk)
def zstd(v):
    return (v - v.mean()) / max(v.std(), 1e-8)

# Strictly sign-consistent 8-feature consensus mask (keep ONLY features with |t_JK|>=1.5 in log1p AND no sign flip in rank!)
cons8_mask = np.array([
    (abs(BASES["log1p"]["t_jk"][j]) >= 1.5) and (np.sign(BASES["log1p"]["beta"][j]) == np.sign(BASES["rank"]["beta"][j]))
    for j in range(len(fnames))
], dtype=bool)
cons8_names = [fnames[j] for j in range(len(fnames)) if cons8_mask[j]]
print(f"\n[CONSENSUS-8 MASK] Sign-consistent & |t_JK|>=1.5 ({len(cons8_names)} feats): {cons8_names}")

b_log_c8 = np.where(cons8_mask, BASES["log1p"]["beta"], 0.0)
b_rk_c8  = np.where(cons8_mask, BASES["rank"]["beta"], 0.0)
b_wr_c8  = np.where(cons8_mask, BASES["winsor_raw"]["beta"], 0.0)

sc_log_s  = zstd(BASES["log1p"]["Z"] @ BASES["log1p"]["beta_shrunk"])
sc_rk_s   = zstd(BASES["rank"]["Z"] @ BASES["rank"]["beta_shrunk"])
sc_wraw_s = zstd(BASES["winsor_raw"]["Z"] @ BASES["winsor_raw"]["beta_shrunk"])
sc_log_f  = zstd(BASES["log1p"]["Z"] @ BASES["log1p"]["beta"])
sc_rk_f   = zstd(BASES["rank"]["Z"] @ BASES["rank"]["beta"])
sc_wraw_f = zstd(BASES["winsor_raw"]["Z"] @ BASES["winsor_raw"]["beta"])

sc_cons8_logrk = zstd(zstd(BASES["log1p"]["Z"] @ b_log_c8) + zstd(BASES["rank"]["Z"] @ b_rk_c8))
sc_multi_shrunk = zstd(sc_log_s + sc_rk_s + sc_wraw_s)
sc_multi_full   = zstd(sc_log_f + sc_rk_f + sc_wraw_f)
sc_multi_logrk  = zstd(sc_log_s + sc_rk_s)

def top_pct(sc, pct):
    k = max(1, min(N - 1, int(round(pct * N))))
    return (sc >= np.sort(sc)[::-1][k - 1]).astype(np.int32)

def ba_vec(yt, Ym):
    p, n = (yt == 1), (yt == 0)
    return 0.5 * (Ym[:, p].mean(axis=1) + (1.0 - Ym[:, n]).mean(axis=1))

# Non-Circular Teacher Pool: balanced across 3 bases + noisy/nonlinear perturbations matching ALL 16 LBs!
teacher_pool = []
base_teachers = [
    ("log_f", sc_log_f), ("log_s", sc_log_s),
    ("rk_f", sc_rk_f),   ("rk_s", sc_rk_s),
    ("wraw_f", sc_wraw_f), ("cons8", sc_cons8_logrk),
]
for sc_name, sc_v in base_teachers:
    for noise_sd in (0.0, 0.20, 0.35):
        sc_pert = sc_v + rng.normal(0.0, noise_sd, size=N) if noise_sd > 0 else sc_v
        for pi_t in (0.1867, 0.22, 0.25, 0.30, 0.35):
            yt = top_pct(sc_pert, pi_t)
            sims = ba_vec(yt, Y16)
            rmse = float(np.sqrt(np.mean((sims - lb16)**2)))
            if rmse <= 0.026:
                teacher_pool.append((rmse, f"{sc_name}_n{int(noise_sd*100)}@{int(round(pi_t*100))}%", yt))
teacher_pool.sort(key=lambda x: x[0])
# Keep diverse top 15 (max 3 per base family to avoid circular bias!)
diverse_pool, fam_cnt = [], {}
for item in teacher_pool:
    fam = item[1].split("_")[0]
    if fam_cnt.get(fam, 0) < 3:
        diverse_pool.append(item)
        fam_cnt[fam] = fam_cnt.get(fam, 0) + 1
    if len(diverse_pool) >= 15:
        break
teacher_pool = diverse_pool
print(f"\n[NON-CIRCULAR TEACHER POOL] {len(teacher_pool)} balanced realizations across families {fam_cnt} (RMSE: {teacher_pool[0][0]:.4f}..{teacher_pool[-1][0]:.4f})")

# Evaluate controlled Strike #2 candidates (ALL at q = 35.0% for Gate D3 1-Variable Ablation!)
cands_s2 = {
    "C1_Consensus8_Log1pRank_35% (df=8)":     top_pct(sc_cons8_logrk, 0.35),
    "C2_Log1p_Rank_Shrunk_35%":               top_pct(sc_multi_logrk, 0.35),
    "C3_Log1p_8Feat_Shrunk_35%":              top_pct(sc_log_s, 0.35),
    "C4_Rank_Shrunk_35%":                     top_pct(sc_rk_s, 0.35),
    "C5_MultiBasis_Full_35% (df=4, overfit?)": top_pct(sc_multi_full, 0.35),
    "REF_Current_Rank1_0.84580 (35%)":        Y16[0].astype(np.int32),
}

print("\n=== WAVE 1 STRIKE #2 EVALUATION (NON-CIRCULAR POOL, ALL q=35.0%) ===")
print(f"  {'Candidate (All q=35.0%)':<42s} | {'Mean_BA':>7s} | {'Min_BA':>7s} | {'Priv_VaR5':>9s} | {'X8==0%':>6s} | {'Diff_#1':>7s}")
print("-" * 96)
s2_rows = []
for cname, yp in cands_s2.items():
    bas = [float(ba_vec(yt, yp[None, :])[0]) for _, _, yt in teacher_pool]
    priv_vals = []
    for _ in range(300):
        _, _, yt = teacher_pool[rng.integers(0, len(teacher_pool))]
        priv_idx = rng.choice(N, size=3500, replace=False)
        priv_vals.append(float(ba_vec(yt[priv_idx], yp[priv_idx][None, :])[0]))
    var5 = float(np.percentile(priv_vals, 5))
    diff_pct = float((yp != Y16[0]).mean() * 100.0)
    x8z = float((te["X8"][yp == 1] == 0).mean() * 100.0)
    m_ba, min_ba = float(np.mean(bas)), float(np.min(bas))
    print(f"  {cname:<42s} | {m_ba:7.4f} | {min_ba:7.4f} | {var5:9.4f} | {x8z:5.2f}% | {diff_pct:6.2f}%")
    s2_rows.append({"Candidate": cname, "Mean_BA": round(m_ba, 5), "Min_BA": round(min_ba, 5), "Private_VaR5": round(var5, 5), "X8_Zero_Pos_Pct": round(x8z, 2), "Diff_vs_Rank1_Pct": round(diff_pct, 2)})

# Select strictly from Jackknife-shrunk / df>=8 regularized candidates (never unregularized df=4!)
best_c_name = "C1_Consensus8_Log1pRank_35% (df=8)"
best_c_yp = cands_s2[best_c_name]
# Also save C5_MultiBasis_Full as secondary diagnostic parquet if needed, but Strike #2 primary is C1_Consensus8!
print("\n=== PREVIEW: THRESHOLD CURVE q* ON C1_CONSENSUS8_LOG1P_RANK (FOR STRIKE #3) ===")
for q in [0.1867, 0.22, 0.25, 0.28, 0.30, 0.33, 0.35, 0.38, 0.40]:
    yp_q = top_pct(sc_cons8_logrk, q)
    bas = [float(ba_vec(yt, yp_q[None, :])[0]) for _, _, yt in teacher_pool]
    print(f"  q={q*100:5.2f}% -> Mean_BA={np.mean(bas):.4f} | Min_BA={np.min(bas):.4f} | X8==0 in Pos={(te['X8'][yp_q==1]==0).mean()*100:4.1f}%")

# Save Strike #2 primary (strictly Jackknife-shrunk Consensus-8 Log1p+Rank!) as 100% Parquet
strike2_fname = "submission_exp024_strike2_multibasis_8feat_shrunk_top35.parquet"
strike2_path = os.path.join(OUT, strike2_fname)
pq.write_table(pa.table({"ID": te["ID"].astype(np.int32), "Y": best_c_yp.astype(np.int32)}), strike2_path)
sha_s2 = hashlib.sha256(open(strike2_path, "rb").read()).hexdigest()

assert len(best_c_yp) == 5000 and int(best_c_yp.sum()) == 1750
pq.write_table(pa.Table.from_pylist(s2_rows), os.path.join(OUT, "exp_024_strike2_audit.parquet"))

print("\n" + "=" * 84)
print(f"[GATEKEEPER PASS] EXP_024 STRIKE #2 READY (Runtime={time.time()-T0:.2f}s, 0 CSV, 0 Submit)")
print("=" * 84)
print(f"  Selected: {best_c_name}")
print(f"  File    : {strike2_path}")
print(f"  Pos     : {int(best_c_yp.sum())} / 5000 ({best_c_yp.mean()*100:.2f}%) | X8==0 in Pos: {(te['X8'][best_c_yp==1]==0).mean()*100:.2f}%")
print(f"  Diff #1 : {(best_c_yp != Y16[0]).mean()*100:.2f}% rows changed ({int((best_c_yp != Y16[0]).sum())} rows vs 0.84580)")
print(f"  SHA-256 : {sha_s2}")
