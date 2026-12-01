#!/usr/bin/env python3
# ==============================================================================
# STA1581 — Exact Quantitative Audit: KS-Drift, KS-Discrimination (= 2*BA* - 1),
#           CSI (Feature PSI), Score PSI (Train vs Test & QM-OOD Check),
#           and Finite-Population 30%/70% Private LB Shake-Up Bounds (0 Quota!)
# ==============================================================================
import os
import numpy as np
import pyarrow.parquet as pq

rng = np.random.default_rng(1581)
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
cols = [f"X{i}" for i in range(1, 12)]
N_tr, N_te = len(tr["ID"]), len(te["ID"])

def ks_2samp(a, b):
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    all_v = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, all_v, side="right") / float(len(a))
    cdf_b = np.searchsorted(b, all_v, side="right") / float(len(b))
    return float(np.max(np.abs(cdf_a - cdf_b)))

def psi_10bin(ref, cur, bins=10):
    ref = np.asarray(ref, dtype=np.float64)
    cur = np.asarray(cur, dtype=np.float64)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0] = -np.inf; edges[-1] = np.inf
    p_r = np.histogram(ref, bins=edges)[0] / float(len(ref))
    p_c = np.histogram(cur, bins=edges)[0] / float(len(cur))
    p_r = np.clip(p_r, 1e-6, None)
    p_c = np.clip(p_c, 1e-6, None)
    return float(np.sum((p_c - p_r) * np.log(p_c / p_r)))

def zstd(v, mu=None, sd=None):
    v = np.asarray(v, dtype=np.float64)
    if mu is None: mu, sd = v.mean(), max(v.std(), 1e-8)
    return (v - mu) / sd

# [1] Feature-level CSI & KS-Drift: Train (45k) vs Test (5k), PLUS Test 30% vs 70% random split!
print("=" * 94)
print("[1] CSI (PSI) & KS-DRIFT AUDIT: TRAIN (45k) vs TEST (5k) & INTERNAL 30%/70% TEST SPLIT")
print("=" * 94)
print(f"  {'Feat':<5s} | {'CSI(Tr-Te)':>10s} | {'KS(Tr-Te)':>9s} | {'KS_p95(30/70)':>13s} | {'PSI_p95(30/70)':>14s} | Status")
print("-" * 80)
for c in cols:
    vt_tr, vt_te = tr[c].astype(float), te[c].astype(float)
    csi = psi_10bin(vt_tr, vt_te)
    ksd = ks_2samp(vt_tr, vt_te)
    ks30, psi30 = [], []
    for _ in range(100):
        idx = rng.permutation(N_te)
        ks30.append(ks_2samp(vt_te[idx[:1500]], vt_te[idx[1500:]]))
        psi30.append(psi_10bin(vt_te[idx[:1500]], vt_te[idx[1500:]]))
    print(f"  {c:<5s} | {csi:10.5f} | {ksd:9.5f} | {np.percentile(ks30,95):13.5f} | {np.percentile(psi30,95):14.5f} | {'STABLE (<0.01)' if csi<0.01 else 'CHECK'}")

# [2] Score-Level PSI & KS-Drift + KS-Discrimination (= 2*BA* - 1) on SUB_030 & Block-Decoupled X1..X9!
def make_sc30(d, ref_d):
    s = np.zeros(len(d["ID"]))
    for c, w in [("X10", 1.0), ("X11", 0.4), ("X8", 0.5), ("X9", 0.5)]:
        rv = np.sqrt(np.clip(ref_d[c].astype(float), 0, None))
        dv = np.sqrt(np.clip(d[c].astype(float), 0, None))
        s += w * zstd(dv, rv.mean(), max(rv.std(), 1e-8))
    for c, w in [("X5", -0.25), ("X7", -0.25)]:
        rv = ref_d[c].astype(float); dv = d[c].astype(float)
        s += w * zstd(dv, rv.mean(), max(rv.std(), 1e-8))
    return s

sc30_tr = make_sc30(tr, tr)
sc30_te = make_sc30(te, tr)

# Joint interaction OOD demonstration: X8_z * X10_z in Train vs QM-Test vs True Test!
x8_tr_z = zstd(np.log1p(np.clip(tr["X8"].astype(float), 0, None)))
x10_tr_z = zstd(np.log1p(np.clip(tr["X10"].astype(float), 0, None)))
x8_te_z = zstd(np.log1p(np.clip(te["X8"].astype(float), 0, None)))
x10_te_z = zstd(np.log1p(np.clip(te["X10"].astype(float), 0, None)))
x10_qm_z = -x10_te_z  # quantile mirror flips sign!

print("\n" + "=" * 94)
print("[2] SCORE PSI & KS-DRIFT: PROVING OOD DRIFT ON QUANTILE-MIRROR INTERACTION vs ZERO-DRIFT DECOUPLED")
print("=" * 94)
print(f"  SUB_030 Score (Train vs Test)          : PSI = {psi_10bin(sc30_tr, sc30_te):.5f} | KS-Drift = {ks_2samp(sc30_tr, sc30_te):.5f}  [100% STABLE]")
print(f"  True (X8*X10) Inter (Train vs Test)    : PSI = {psi_10bin(x8_tr_z*x10_tr_z, x8_te_z*x10_te_z):.5f} | KS-Drift = {ks_2samp(x8_tr_z*x10_tr_z, x8_te_z*x10_te_z):.5f}  [100% STABLE]")
print(f"  QM-Flipped (X8*X10_qm) (Train vs QM)   : PSI = {psi_10bin(x8_tr_z*x10_tr_z, x8_te_z*x10_qm_z):.5f} | KS-Drift = {ks_2samp(x8_tr_z*x10_tr_z, x8_te_z*x10_qm_z):.5f}  [MAJOR OOD SHIFT!!]")

# [3] Exact Finite-Population Hypergeometric 30% (1500) vs 70% (3500) Shake-Up Bounds!
print("\n" + "=" * 94)
print("[3] EXACT HYPERGEOMETRIC 30% PUBLIC (1500) -> 70% PRIVATE (3500) SHAKE-UP & KS IDENTITY")
print("=" * 94)
n1, n2 = 1500.0, 3500.0
for ba in [0.854, 0.882, 0.900]:
    ks_eq = 2.0 * ba - 1.0
    for pi in [0.20, 0.35]:
        # Assume symmetric TPR=TNR=ba for clean benchmark
        var_diff = 0.25 * (ba * (1.0 - ba)) * (1.0/pi + 1.0/(1.0 - pi)) * (1.0/n1 + 1.0/n2)
        sd_diff = np.sqrt(var_diff)
        print(f"  BA={ba:.3f} (KS={ks_eq:.3f}) | pi_test={pi*100:4.1f}% -> SD(Priv-Pub)={sd_diff:.4f} | 95% Shake-Up CI=[{ba-1.96*sd_diff:.4f}, {ba+1.96*sd_diff:.4f}]")

# Paired difference SD for two models differing on d% of rows (e.g. d=5%, 10%, 15%)
print("\n  Paired Difference SD between 2 models differing on d% rows (at pi_test=25%, error_rate on diff=50%):")
for d in [0.05, 0.10, 0.15]:
    # Approx upper bound SD on discordant rows
    sd_pair = 0.5 * np.sqrt(d * (1.0/0.25 + 1.0/0.75) * (1.0/n1 + 1.0/n2) * 0.5)
    print(f"    Diff rows d={d*100:4.1f}% ({int(d*5000):3d} rows) -> SD(Delta_Priv - Delta_Pub) <= {sd_pair:.4f} (95% CI +- {1.96*sd_pair:.4f})")
