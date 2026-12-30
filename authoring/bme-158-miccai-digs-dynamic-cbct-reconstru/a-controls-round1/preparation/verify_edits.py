import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
s=s.replace('    "tumor_tre_mm": 3.78,','    "preview_mae": 0.04,').replace('    "tumor_tre_mm": 7.20,','    "preview_mae": 0.09,')
s=s.replace('"dvf_epe_mm": 2.65','"tracking_mm": 2.65').replace('"dvf_epe_mm": 4.05','"tracking_mm": 4.05')
s=s.replace('    np.savez(scan_path, **bundle["scan_input"])','''    # Replay in order before making any scan file available to the CLI.
    from stream_eval import stream_scan
    failures = []
    try:
        lines, offsets, preview_mae = stream_scan(bundle["scan_input"], bundle["gt"])
    except Exception as exc:
        failures.append(f"Live panel failed: {type(exc).__name__}: {exc}")
        lines = offsets = preview_mae = None
    np.savez(scan_path, **bundle["scan_input"])''')
s=s.replace('        failures = []\n        if not (100', '''        if lines is not None:
            try:
                with np.load(os.path.join(out_dir, "panel.npz"), allow_pickle=False) as logged:
                    for key, ref in [("mono", lines), ("shift", offsets)]:
                        v = logged[key]
                        assert v.dtype == np.float32 and v.shape == ref.shape
                        assert np.max(np.abs(ref-v)) <= 1e-5, f"Live and saved {key} disagree"
            except Exception as exc:
                failures.append(f"Panel replay mismatch: {exc}")
        if not (100''')
s=s.replace('            "vol_rmse_e3": round(vol_rmse_e3, 4),','''            "preview_mae": preview_mae,
            "tracking_mm": .85*dvf_epe_mm+.15*tumor_tre_mm,
            "vol_rmse_e3": vol_rmse_e3,''')
for k in ['moving_dssim','heldout_proj_nrmse_pct','dvf_epe_mm','tumor_tre_mm','jac_det_mae']:
    s=s.replace(f'round({k}, 4),',f'{k},')
s=s.replace('            if metrics[mk] > ceil:', '''            if metrics[mk] is None or not math.isfinite(metrics[mk]):
                failures.append(f"Missing or nonfinite {mk}")
            elif metrics[mk] > ceil:''')
s=s.replace('                val = float(np.mean', '''                if any(m[mk] is None or not math.isfinite(m[mk]) for m in valid_metrics):
                    pooled_fails.append(f"Missing or nonfinite {mk}")
                    continue
                val = float(np.mean''')
s=s.replace('round(val, 4)','val').replace('round(worst, 4)','worst').replace('                    "ceiling": WORST_CASE_CEILINGS[mk],','''                    "ceiling": WORST_CASE_CEILINGS[mk],
                    "worst_headroom_pct": round(100*(1-worst/WORST_CASE_CEILINGS[mk]),2),''')
s=s.replace('f"tre={m[', '''f"live={m['preview_mae']} tre={m[''')
p.write_text(s)
