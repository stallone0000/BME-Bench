from pathlib import Path
o=Path(__file__).resolve().parent/'original'
s=(o/'regimes.py').read_text()
s='''"""Paired batch audit with private biology, shared drift and extraction faults."""
'''+s[s.index('from dataclasses'):]
s=s[:s.index('REGIME_SPECS')] + '''# Frozen stress families. All loadings and batch histories are center specific.
BASE = dict(
    panel_v1_prob=.47, patient_v_intercept=.2, patient_v_sev_slope=.6,
    panel_mix=[.65,.25,.10], patient_mix=[.40,.37,.23],
    patient_mean_shift=.24, patient_scale_shift=1.08,
    idio_std=.056, noise_std=(.058,.064), tech_strength=(.18,.32),
    offdiag_scale=.39, version_offset_scale=.74, version_mix_diff=.33,
    panel_sparse_rate=.025, panel_burst_prob=.025, patient_sparse_rate=.028,
    patient_burst_prob=.045, burst_size_range=(3,5),
    ct_miss_base=-1.75, slide_miss_base=-1.30, stream_miss_sev=.4, stream_miss_v1=.3,
    coord_miss_base=-2.75, coord_miss_sev=.25, coord_miss_v1=.2,
    cox_slope_range=(1.01,1.12), zero=.32, gain=.18, focal=.48, drift=.52
)
REGIME_SPECS = [
    dict(BASE, name="referral", seed_base=861322,
         patient_mix=[.22,.44,.34], patient_mean_shift=.52, patient_scale_shift=1.18,
         patient_v_sev_slope=1.27, drift=.90, focal=.59),
    dict(BASE, name="normalization", seed_base=372085,
         zero=.53, gain=.26, tech_strength=(.24,.42), panel_v1_prob=.39),
    dict(BASE, name="contamination", seed_base=292774,
         panel_sparse_rate=.044, panel_burst_prob=.055, patient_sparse_rate=.044,
         patient_burst_prob=.075, burst_size_range=(4,6), focal=.40),
    dict(BASE, name="attrition", seed_base=691114,
         ct_miss_base=-1.05, slide_miss_base=-.65, stream_miss_sev=.66,
         stream_miss_v1=.56, coord_miss_base=-2.26, coord_miss_sev=.38,
         patient_v_intercept=.58, patient_v_sev_slope=1.1),
]
CENTERS_PER_REGIME = 8
BATCHES = 20
N_PANEL = 800
'''+s[s.index('N_HIST ='):]
s=s.replace('512, 3','800, 3').replace('    labels: np.ndarray','    focal_mask: np.ndarray\n    labels: np.ndarray')
s=s.replace('    idio_std: float,','    idio_std: float,\n    drift: float,\n    focal: float,').replace('Tuple[np.ndarray, np.ndarray]:\n    """Sample','Tuple[np.ndarray, np.ndarray, np.ndarray]:\n    """Sample')
s=s.replace('    z = np.empty((n,','''    f_common[:,0] += np.repeat(rng.normal(0, drift, BATCHES), n//BATCHES)
    z = np.empty((n,''')
s=s.replace('    z = np.clip(z,','''    # A genuine localized change in one descriptor (before any local mixing).
    focal_mask = np.zeros_like(z, dtype=bool)
    i, m = np.where(rng.random((n,3)) < focal)
    j = rng.integers(16, size=len(i))
    focal_mask[i,m,j] = True
    z[i,m,j] += rng.uniform(1.35, 2.85, len(i)) * rng.choice([-1.,1.],len(i))
    z = np.clip(z,''').replace('return z, severity','return z, severity, focal_mask')
s=s.replace('    z_panel, _ =','    z_panel, _, _ =').replace('    z_patients, sev_patients =','    z_patients, sev_patients, focal_mask =')
s=s.replace('        mean_shift=0.0,','        mean_shift=0.0, drift=0., focal=.68,').replace('        mean_shift=spec','        drift=spec["drift"], focal=spec["focal"],\n        mean_shift=spec')
s=s.replace('spec["patient_v_sev_slope"] * sev_std','spec["patient_v_sev_slope"] * sev_std\n                        + np.repeat(rng.normal(0,.85,BATCHES), N_PATIENTS//BATCHES)')
s=s.replace('        if spec["name"] == "severity_coupled_versions" and m == 0:\n            diff_scale *= 0.72\n','')
s=s.replace('    miss_mask = np.zeros','''    # Changing normalization applied to the entire export including QC.
    bias = rng.normal(0, spec["zero"], (BATCHES,3,16))
    gain = np.exp(np.clip(rng.normal(0, spec["gain"], bias.shape), -.56, .56))
    for arr in (local_panel, x_local_full):
        runs = arr.reshape(BATCHES,-1,3,16)
        runs *= gain[:,None]
        runs += bias[:,None]

    miss_mask = np.zeros''')
s=s.replace('        fault_mask=np.ascontiguousarray','        focal_mask=focal_mask,\n        fault_mask=np.ascontiguousarray')
Path('regimes.py').write_text(s)
s=(o/'verify.py').read_text().replace('Independent blind verifier','Hidden verifier').replace('6 hidden biomedical regimes x 4','4 hidden biomedical regimes x 8').replace('all_24','all_32').replace('}/24','}/32').replace('pooled_6','pooled_4').replace('}/6 regimes','}/4 regimes')
s=s.replace('    fault_mask: np.ndarray,','    fault_mask: np.ndarray,\n    focal_mask: np.ndarray,').replace('                            center.fault_mask,','                            center.fault_mask,\n                            center.focal_mask,')
s=s.replace('clean_mask = obs & (~fault_mask)','clean_mask = obs & (~fault_mask) & (~focal_mask)')
s=s[:s.index('    s_hist = s_all')] + '''    localized = obs & focal_mask & ~fault_mask
    focal = float(np.mean(np.abs(y[localized] - z[localized])))

'''+s[s.index('    s_eval = s_all'):]
s=s.replace('"order": float(np.sqrt(np.mean([m["order_sq"] for m in center_metrics_list])))','"focal": float(np.mean([m["focal"] for m in center_metrics_list]))').replace('"order_sq": order_sq','"focal": focal').replace('"order":','"focal":')
s=s.replace('stderr=subprocess.PIPE','stderr=None')
# No historical reference scores in candidate process.
s=s.replace('sub_s = np.ascontiguousarray(r_all[:64], dtype=np.float64)','sub_s = net.scores(center.x_local[:64])')
Path('verify.py').write_text(s)
