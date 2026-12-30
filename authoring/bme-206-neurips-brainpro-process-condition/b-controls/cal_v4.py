"""Quick calibration check v4 for 18-24% headroom on all 10 SLA checks."""
import time
import numpy as np
import calibrate as cal

REGIMES_V4 = [
    # Affective (cue=0)
    ("aff_01_nominal",       0, dict(c_lo=36, c_hi=48, overlap=0.38, sigma_range=(1.25, 2.05), u_std=0.14, v_std=0.12, ref_drift=22.0, ref_blink=42.0, ref_line=12.0, fault_rate=0.07, vis_prob=0.52, z_std_sh=7.0, z_std_sel=7.6)),
    ("aff_02_gain_ref",      0, dict(c_lo=34, c_hi=44, overlap=0.40, sigma_range=(1.32, 2.15), u_std=0.19, v_std=0.18, ref_drift=34.0, ref_blink=68.0, ref_line=20.0, fault_rate=0.08, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("aff_03_collinear",     0, dict(c_lo=34, c_hi=44, overlap=0.70, sigma_range=(1.25, 2.05), u_std=0.15, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("aff_04_heavy_faults",  0, dict(c_lo=36, c_hi=46, overlap=0.42, sigma_range=(1.25, 2.05), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=14.0, fault_rate=0.15, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    # Motor (cue=1)
    ("mot_05_sparse_vis",    1, dict(c_lo=34, c_hi=42, overlap=0.44, sigma_range=(1.25, 2.05), u_std=0.16, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.45, z_std_sh=7.0, z_std_sel=7.6)),
    ("mot_06_nonstat_chirp", 1, dict(c_lo=36, c_hi=46, overlap=0.45, sigma_range=(1.32, 2.12), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=15.0, fault_rate=0.09, vis_prob=0.50, f_drift=2.6, env_depth=0.55, z_std_sh=7.0, z_std_sel=7.6)),
    ("mot_07_bridge_offset", 1, dict(c_lo=34, c_hi=44, overlap=0.42, sigma_range=(1.25, 2.10), u_std=0.17, v_std=0.16, ref_drift=26.0, ref_blink=56.0, ref_line=16.0, fault_rate=0.14, fault_weights=[0.45, 0.10, 0.45], vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("mot_08_low_channels",  1, dict(c_lo=30, c_hi=34, overlap=0.44, sigma_range=(1.22, 1.98), u_std=0.16, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.52, z_std_sh=7.0, z_std_sel=7.6)),
    # Residual (cue=2)
    ("res_09_full_weight",   2, dict(c_lo=36, c_hi=48, overlap=0.42, sigma_range=(1.28, 2.10), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=50.0, ref_line=14.0, fault_rate=0.08, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("res_10_heterosced",    2, dict(c_lo=34, c_hi=44, overlap=0.42, sigma_range=(0.85, 3.00), u_std=0.17, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=15.0, fault_rate=0.09, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("res_11_highfreq_inc",  2, dict(c_lo=36, c_hi=46, overlap=0.42, sigma_range=(1.25, 2.05), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=55.0, ref_line=18.0, fault_rate=0.09, vis_prob=0.50, freq_sh=[3.6, 6.8, 10.8, 15.8], freq_sel=[5.2, 9.0, 13.5, 19.8], z_std_sh=6.8, z_std_sel=7.4)),
    ("res_12_compound",      2, dict(c_lo=32, c_hi=42, overlap=0.56, sigma_range=(1.32, 2.18), u_std=0.18, v_std=0.17, ref_drift=28.0, ref_blink=60.0, ref_line=17.0, fault_rate=0.12, vis_prob=0.48, z_std_sh=7.0, z_std_sel=7.6)),
]

rng = np.random.default_rng(20260404)
n = 12
gen = np.zeros((12, n, 5))
ref = np.zeros((12, n, 5))
t0 = time.perf_counter()
for r_i, (rname, cue, cfg) in enumerate(REGIMES_V4):
    for w_i in range(n):
        w = cal.generate_window(rng, cue, cfg)
        ab_prior = cal.build_ar2_prior_banded(w['dynamics'])
        gen[r_i, w_i] = cal.score_window(w, cal.solve_z_given_g_w(w['eeg'], w['fields'], w['sigma'], w['g'], w['clean_mask'].astype(np.float64), ab_prior))
        ref[r_i, w_i] = cal.score_window(w, cal.ref_solver(w['eeg'], w['visible'], w['fields'], w['dynamics'], w['sigma'], do_affine=True, do_fault=True))
    print(f"{rname:22s} | GEN:{np.round(np.sqrt(gen[r_i].mean(0)), 3)} | REF:{np.round(np.sqrt(ref[r_i].mean(0)), 3)}")

for lbl, arr in [("GENIE", gen), ("REF_SOLVER", ref)]:
    reg = np.sqrt(arr.mean(1))
    pool = np.sqrt(arr.mean((0, 1)))
    worst = reg.max(0)
    print(f"\n=== {lbl} ===")
    for i, nm in enumerate(cal.NAMES):
        hp = 100.0 * (cal.CEIL_POOL[i] - pool[i]) / cal.CEIL_POOL[i]
        hw = 100.0 * (cal.CEIL_WORST[i] - worst[i]) / cal.CEIL_WORST[i]
        print(f"  {nm:10s}: pooled={pool[i]:.4f} ({cal.CEIL_POOL[i]}, hr={hp:+.1f}%) | worst={worst[i]:.4f} ({cal.CEIL_WORST[i]}, hr={hw:+.1f}%)")
print(f"\nElapsed: {time.perf_counter()-t0:.1f}s")
