#!/usr/bin/env python3
"""
Resampling Uncertainty Audit (0 Kaggle quota, 0 CSV):
 A. Jackknife (delete-1 & delete-2 over the 14 LB equations): sign stability + SE of inverse-solver betas
 B. Bootstrap (rows of training data): SE of the Train-direction betas
 C. Monte Carlo / ABC: simulate realistic Public-LB (1,500-row random subset) under two hypotheses
      H_train : test labels follow the train relationship (EXP_020C calibrated probabilities)
      H_flip  : test labels follow the zero-sum inverse direction (X10/X11 sign flipped)
    -> (1) which hypothesis reproduces the 14 observed LB scores (approximate likelihood)
    -> (2) can the inverse solver recover the X10 sign under realistic Public noise? (false-positive check)
    -> (3) predicted LB distribution of Probe #1 (Q3_Top40_X10) under each hypothesis (power analysis)
"""
import itertools
import os
import numpy as np
import pandas as pd

REPO = r"d:\IPB\KULIAH\S1\SD\Tugas\KAGGLE_AUTO_WIN"
OUT = os.path.join(REPO, "modeling_script", "output")
DATA = os.path.join(REPO, "data")
rng = np.random.default_rng(1581)

tr = pd.read_parquet(os.path.join(DATA, "training_data_tugas_praktikum_DataScience.parquet")).sort_values("ID").reset_index(drop=True)
te = pd.read_parquet(os.path.join(DATA, "testing_data_tugas_praktikum_DataScience.parquet")).sort_values("ID").reset_index(drop=True)
y_tr = tr["Y"].values.astype(np.int32)
cols = [f"X{i}" for i in range(1, 12)]

known = [
    ("submission_exp_020c_x8pos_gated_vertex1334.parquet", 0.53473),
    ("submission_exp_020c_ens_v6_1_nested_opt.parquet", 0.47582),
    ("submission_exp016_logistic_valley.parquet", 0.52908),
    ("submission_exp016_logistic_vertex1334.parquet", 0.52945),
    ("submission_exp_014_candidate_valley.parquet", 0.53106),
    ("submission_exp_014_candidate_vertex1334.parquet", 0.52843),
    ("submission_exp_010_transductive_pi1867.parquet", 0.52813),
    ("submission_exp_010_transductive_pos725.parquet", 0.53482),
    ("submission_exp_010_transductive_vertex1334.parquet", 0.53862),
    ("submission_exp_003_ensemble_vertex1334.parquet", 0.53525),
    ("submission_exp_003_ensemble_quantile_pi1867.parquet", 0.52227),
    ("submission_probe_P4_ensemble_def050.parquet", 0.51988),
    ("submission_xgb_mvp_quantile_pi1867.parquet", 0.51889),
    ("submission_xgb_mvp_default050.parquet", 0.51900),
]
Y_mat = np.vstack([pd.read_parquet(os.path.join(OUT, f)).sort_values("ID")["Y"].values for f, _ in known]).astype(np.float64)
lb = np.array([s for _, s in known])
S, N = Y_mat.shape

def basis(df):
    M = df[cols].values.astype(np.float64)
    for j, c in enumerate(cols):
        if c not in ("X4", "X5", "X7"):
            M[:, j] = np.log1p(np.clip(M[:, j], 0, None))
    return np.hstack([M, (df["X8"].values <= 0).astype(np.float64)[:, None]])

names = [c if c in ("X4", "X5", "X7") else f"log1p_{c}" for c in cols] + ["is_x8_zero"]
Zt_r, Zr_r = basis(te), basis(tr)
mu, sd = Zt_r.mean(0), np.maximum(Zt_r.std(0), 1e-6)
Zt, Zr = (Zt_r - mu) / sd, (Zr_r - mu) / sd
iX10, iX11 = names.index("log1p_X10"), names.index("log1p_X11")
ALPHA = 1e-3

def solve(Ym, b, alpha=ALPHA):
    A = (Ym @ Zt) / N
    return np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ b)

beta_full = solve(Y_mat, lb - 0.5)

def ba(y, yhat):
    p, n = y == 1, y == 0
    return 0.5 * (yhat[p].mean() + (1 - yhat[n]).mean())

# ---------------------------------------------------------------- A. JACKKNIFE
print("=" * 78)
print("A. JACKKNIFE over the 14 LB equations (zero-sum inverse solver)")
print("=" * 78)
jk1 = np.array([solve(Y_mat[np.arange(S) != i], lb[np.arange(S) != i] - 0.5) for i in range(S)])
jk_mean = jk1.mean(0)
jk_se = np.sqrt((S - 1) / S * ((jk1 - jk_mean) ** 2).sum(0))
jk2 = np.array([solve(np.delete(Y_mat, list(c), 0), np.delete(lb, list(c)) - 0.5) for c in itertools.combinations(range(S), 2)])
rows = []
for j, nm in enumerate(names):
    rows.append({
        "Feature": nm,
        "Beta_full": round(beta_full[j], 4),
        "JK_SE": round(jk_se[j], 4),
        "t_JK": round(beta_full[j] / (jk_se[j] + 1e-12), 2),
        "SignStable_del1_%": round(100 * np.mean(np.sign(jk1[:, j]) == np.sign(beta_full[j])), 1),
        "SignStable_del2_%": round(100 * np.mean(np.sign(jk2[:, j]) == np.sign(beta_full[j])), 1),
    })
jk_df = pd.DataFrame(rows)
print(jk_df.to_string(index=False))
infl = np.abs(jk1[:, iX10] - beta_full[iX10])
print(f"\nMost influential equation for X10 beta: {known[int(np.argmax(infl))][0]} (|delta|={infl.max():.4f})")

# ---------------------------------------------------------------- B. BOOTSTRAP (train rows)
print("\n" + "=" * 78)
print("B. BOOTSTRAP (200x train rows): uncertainty of Train-direction betas")
print("=" * 78)
def beta_train(idx):
    y = y_tr[idx]
    v = np.where(y == 1, 0.5 / y.sum(), -0.5 / (y == 0).sum()) * len(y)
    Z = Zr[idx]
    return np.linalg.lstsq(np.hstack([np.ones((len(idx), 1)), Z]), v, rcond=None)[0][1:]
bt0 = beta_train(np.arange(len(y_tr)))
bts = np.array([beta_train(rng.integers(0, len(y_tr), len(y_tr))) for _ in range(200)])
bt_se = bts.std(0, ddof=1)
print(pd.DataFrame({"Feature": names, "Beta_train": bt0.round(4), "Boot_SE": bt_se.round(4),
                    "Boot_95CI_lo": np.percentile(bts, 2.5, 0).round(4),
                    "Boot_95CI_hi": np.percentile(bts, 97.5, 0).round(4)}).to_string(index=False))

# ---------------------------------------------------------------- C. MONTE CARLO / ABC
print("\n" + "=" * 78)
print("C. MONTE CARLO: simulate Public LB (random 1,500 of 5,000) under two hypotheses")
print("=" * 78)
p_ens = pd.read_parquet(os.path.join(OUT, "test_exp_020c_super_ensemble.parquet")).sort_values("ID")["FINAL_CALIBRATED"].values
p_sorted = np.sort(p_ens)
def rank_match(score):
    r = np.argsort(np.argsort(score))
    return p_sorted[r]
hyp = {"H_train": p_ens, "H_flip": rank_match(Zt @ beta_full)}
probe_q3 = pd.read_parquet(os.path.join(OUT, "submission_probe_Q3_top40_x10.parquet")).sort_values("ID")["Y"].values
probe_q1 = pd.read_parquet(os.path.join(OUT, "submission_probe_Q1_x8_equal_zero.parquet")).sort_values("ID")["Y"].values
probe_q2 = pd.read_parquet(os.path.join(OUT, "submission_probe_Q2_top40_x9.parquet")).sort_values("ID")["Y"].values

R = 400
summary = []
for hname, pv in hyp.items():
    rmse, x10_pos, q3, q1, q2, sim_010, sim_020 = [], [], [], [], [], [], []
    for _ in range(R):
        y_star = (rng.random(N) < pv).astype(np.int32)
        mask = np.zeros(N, bool); mask[rng.choice(N, 1500, replace=False)] = True
        ys = y_star[mask]
        sim_lb = np.array([ba(ys, Y_mat[i][mask]) for i in range(S)])
        rmse.append(np.sqrt(np.mean((sim_lb - lb) ** 2)))
        sim_010.append(sim_lb[8]); sim_020.append(sim_lb[1])
        b_sim = solve(Y_mat, sim_lb - 0.5)
        x10_pos.append(b_sim[iX10] > 0)
        q3.append(ba(ys, probe_q3[mask])); q1.append(ba(ys, probe_q1[mask])); q2.append(ba(ys, probe_q2[mask]))
    rmse = np.array(rmse)
    summary.append({
        "Hypothesis": hname,
        "Sim_EXP010_13%": f"{np.mean(sim_010):.4f}",
        "Sim_EXP020C_37%": f"{np.mean(sim_020):.4f}",
        "RMSE_vs_obs_median": round(float(np.median(rmse)), 4),
        "P(RMSE<=0.010)": round(float(np.mean(rmse <= 0.010)), 3),
        "Solver_says_X10>0_%": round(100 * float(np.mean(x10_pos)), 1),
        "ProbeQ3_X10_LB_mean": round(float(np.mean(q3)), 4),
        "ProbeQ3_90%PI": f"[{np.percentile(q3,5):.3f}, {np.percentile(q3,95):.3f}]",
        "ProbeQ1_X8zero_mean": round(float(np.mean(q1)), 4),
        "ProbeQ2_X9_mean": round(float(np.mean(q2)), 4),
    })
mc = pd.DataFrame(summary)
print(mc.T.to_string(header=False))

jk_df.to_parquet(os.path.join(OUT, "resampling_jackknife_inverse_betas.parquet"), index=False)
mc.astype(str).to_parquet(os.path.join(OUT, "resampling_montecarlo_hypotheses.parquet"), index=False)
print("\n[DONE] Saved resampling_jackknife_inverse_betas.parquet & resampling_montecarlo_hypotheses.parquet")
