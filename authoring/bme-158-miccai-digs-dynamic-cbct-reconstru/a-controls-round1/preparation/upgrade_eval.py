from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
s=s[:s.index('def _run_reconstruct_subprocess')] + Path(sys.argv[2]).read_text()+s[s.index('def _eval_deform_with_ffd_probe'):]
s=s.replace('rc, cli_sec, peak_rss_gib, err_msg =','rc, cli_sec, peak_rss_gib, err_msg, raster_calls =')
s=s.replace('        model_path =', '''        if not raster_calls:
            failures.append("No CUDA GaussianRasterizer.forward with deformJacobians during reconstruction")
        model_path =''')
s=s.replace('            assert np.isfinite(m[k])', '            assert m[k].dtype == np.float32\n            assert np.isfinite(m[k])')
s=s.replace('            "ffd_calls": ffd_calls,','            "ffd_calls": ffd_calls, "transport_renders": raster_calls,')
s=s.replace('    return np.asarray(disp, dtype=np.float32), np.asarray(jac, dtype=np.float32), (','''    for out, suffix in [(disp,(3,)), (jac,(3,3))]:
        assert isinstance(out,np.ndarray) and out.dtype == np.float32
        assert out.shape == (len(ts_np),len(pts_np),*suffix) and np.isfinite(out).all()
    return disp, jac, (''')
s=s.replace('        disp_tr, _, _ =','        disp_tr, K_train, _ =')
s=s.replace('        vol_rmses = []','''        # Check all evaluated splats and acquisition-time ROI probes too.
        for group in (K_train, g_jac_eval):
            det = np.linalg.det(group)
            if not (det.min() >= MIN_JAC_DET_FLOOR and det.max() <= MAX_JAC_DET_CEIL):
                failures.append("Transport determinant outside safety interval")
        vol_rmses = []''')
s=s.replace('        proj_nrmses = []','''        det = np.linalg.det(g_jac_ho)
        if not (det.min() >= MIN_JAC_DET_FLOOR and det.max() <= MAX_JAC_DET_CEIL):
            failures.append("Held-out determinant outside safety interval")
        proj_nrmses = []''')
s=s.replace('        out_a = os.path.join(work_root, "det_run_a")','        out_a = os.path.join(work_root, REGIME_SPECS[0].name, "out")')
s=s[:s.index('        rc_a,')] + '''        rc_b, _, _, err_b, _ = _run_reconstruct_subprocess(r01_scan, out_b, seed=0, timeout_sec=PER_REGIME_TIMEOUT_SEC)
        assert rc_b == 0, f"Repeat failed: {err_b}"
        for key in ("mono", "shift"):
            with np.load(os.path.join(out_a,"panel.npz")) as pa, np.load(os.path.join(out_b,"panel.npz")) as pb:
                assert np.max(np.abs(pa[key]-pb[key])) <= 1e-5

''' + s[s.index('        ma = np.load'):]
s=s.replace('        rss_vals = [c.get("metrics", {}).get("peak_rss_gib", 0.0) for c in regime_cases]\n        peak_rss = max(rss_vals) if rss_vals else 0.0','        peak_rss = _cli_rss')
s=s.replace('total_mem = peak_rss + vram_gib','total_mem = peak_rss + max(vram_gib, _cli_gpu)')
s=s.replace('if vram_gib > MAX_VRAM_GIB:', 'if max(vram_gib, _cli_gpu) > MAX_VRAM_GIB:').replace('Verifier/eval GPU VRAM {vram_gib:.3f}','Peak allocated GPU {max(vram_gib, _cli_gpu):.3f}')
s=s.replace('if peak_rss > MAX_TOTAL_MEM_GIB:', 'if total_mem > MAX_TOTAL_MEM_GIB:').replace('Peak subprocess RSS {peak_rss:.3f}', 'RSS + GPU {total_mem:.3f}')
s=s.replace('"eval_peak_vram_gib": round(vram_gib, 3),','"eval_peak_vram_gib": round(vram_gib, 3),\n                "cli_peak_vram_gib": round(_cli_gpu, 3),')
s=s.replace('    # Aggregate results','    _close_worker()\n    # Aggregate results')
s=s.replace('    # 8.1 Determinism', '    # 8.1 Determinism')
s=s.replace('PER_REGIME_TIMEOUT_SEC = 120.0','PER_REGIME_TIMEOUT_SEC = 180.0')
p.write_text(s)
