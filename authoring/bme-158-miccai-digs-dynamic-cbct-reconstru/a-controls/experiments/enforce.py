from pathlib import Path
p=Path('tests/worker_runner.py')
s=p.read_text().replace('        self.max_ng_seen = 0','        self.max_ng_seen = 0\n        self.dynamic_backward = False')
s=s.replace('    _MONITOR.total_calls += 1','    _MONITOR.total_calls += 1\n    dynamic = False')
s=s.replace('                    _MONITOR.deform_jac_nonidentity_calls += 1','                    _MONITOR.deform_jac_nonidentity_calls += 1\n                    dynamic = True')
s=s.replace('    return _ORIG_FORWARD(', '    result = _ORIG_FORWARD(').replace('\n\nGaussianRasterizer.forward =','''
    if dynamic and result[0].requires_grad and not _MONITOR.dynamic_backward:
        def record(grad):
            if torch.isfinite(grad).all() and torch.count_nonzero(grad):
                _MONITOR.dynamic_backward = True
        result[0].register_hook(record)
    return result


GaussianRasterizer.forward =''')
s=s.replace('            "raster_total_calls":','            "dynamic_backward": _MONITOR.dynamic_backward,\n            "raster_total_calls":')
p.write_text(s)
p=Path('tests/run_verifier.py')
s=p.read_text().replace('Blind Independent Verifier', 'Independent mass-transport verifier')
i=s.index('        r_out = render(')
j=s.index('        loss = r_out',i)
s=s[:i]+'''        # Audit the actual opacity arguments on both render paths and the voxelizer.
        # Compare the VJP through spatial and temporal control grids as well as values.
        from unittest.mock import patch
        calls = []

        def capture(original):
            def audited(module, *args, **kwargs):
                calls.append(kwargs["opacities"] if "opacities" in kwargs else args[1])
                return original(module, *args, **kwargs)
            return audited

        _, jac = gm.deformation(gm.get_xyz, float(cams[3].t))
        expected = gm.get_density / torch.linalg.det(jac)[:, None]
        weights = torch.linspace(0.25, 1.25, len(expected), device="cuda")[:, None]

        def gradients(opacity):
            partials = torch.autograd.grad((weights * opacity).sum(),
                                           (gm._v_grid, gm._t_grid), retain_graph=True)
            return torch.cat([v.flatten() for v in partials])

        reference = gradients(expected)
        with patch.object(GaussianRasterizer, "forward", capture(GaussianRasterizer.forward)), \\
             patch.object(GaussianVoxelizer, "forward", capture(GaussianVoxelizer.forward)):
            r_out = render(cams[3], gm, stage="fine", compute_cov3D_python=False)["render"]
            render(cams[3], gm, stage="fine", compute_cov3D_python=True)
            q_out = query(gm, scene.scanner_cfg["offOrigin"], [32]*3, scene.scanner_cfg["sVoxel"],
                          t_or_idx=float(cams[3].t))["vol"]
        assert len(calls) == 3, "Expected one backend call per path"
        mass_errors, derivative_errors = [], []
        for opacity in calls:
            assert opacity.shape == expected.shape
            err = float(((opacity - expected).abs() / expected.clamp_min(1e-8)).max().detach())
            assert err <= 1e-4, f"Relative opacity error under material transport: {err}"
            mass_errors.append(err)
            delta = (gradients(opacity) - reference).norm() / reference.norm().clamp_min(1e-8)
            assert float(delta) <= 1e-3, f"Mass transport VJP mismatch: {delta}"
            derivative_errors.append(float(delta))
''' + s[j:]
s=s.replace('"grad_norms": grad_norms}', '"grad_norms": grad_norms,\n                            "opacity_errors": mass_errors, "vjp_errors": derivative_errors}')
s=s.replace('                case_rec["metrics"]["raster_deform_jac_cuda_calls"]','                case_rec["checks"]["dynamic_backward"] = bool(cli_resp["dynamic_backward"])\n                case_rec["metrics"]["raster_deform_jac_cuda_calls"]')
s=s.replace('                    xyz = np.asarray(mf["xyz"], dtype=np.float32)','                    assert all(mf[key].dtype == np.float32 for key in ("xyz","density","scaling","rotation"))\n                    xyz = np.asarray(mf["xyz"], dtype=np.float32)')
s=s.replace('    max_prefix_diff = 0.0','    max_prefix_diff = 0.0')
# Interleave two different acquisitions, including post-reset exposures
i=s.index('        split = min(10')
j=s.index('        assert max_prefix_diff',i)
s=s[:i]+'''        ma, sa = replay_panel_stream(npz_a)
        mb, sb = replay_panel_stream(npz_b)
        max_prefix_diff = 0.0
        iso_diff = 0.0
        left, right = (PanelStream(scan["mix"].copy()) for scan in (npz_a, npz_b))

        def compare_step(stream, scan, mono, shift, k):
            if k >= len(mono):
                return 0.0
            frame = [scan[name][k].copy() for name in
                     ("projections", "invalid", "gauge", "monitor", "soft", "scatter", "retain")]
            m, sh = stream.step(*frame)
            error = max(float(np.abs(m - mono[k]).max()), float(np.abs(sh - shift[k]).max()))
            assert math.isfinite(error)
            return error

        for k in range(max(len(ma), len(mb))):
            max_prefix_diff = max(max_prefix_diff, compare_step(left, npz_a, ma, sa, k))
            iso_diff = max(iso_diff, compare_step(right, npz_b, mb, sb, k))

''' + s[j:]
s=s.replace('        results_cases.append(check_panel_causality_isolation(case_0, case_1))','        results_cases.append(check_panel_causality_isolation(case_0, case_1))\n        eval_peak_cuda_bytes = int(torch.cuda.max_memory_allocated())')
s=s.replace('                torch.cuda.reset_peak_memory_stats()\n                probe_rng','                eval_peak_cuda_bytes = max(eval_peak_cuda_bytes, int(torch.cuda.max_memory_allocated()))\n                torch.cuda.reset_peak_memory_stats()\n                probe_rng')
s=s.replace('    """Exact CONTRACT §5.2 preview_mae in nominal camera coordinates."""','    """Worst contiguous five-exposure MAE in nominal camera coordinates."""')
s=s.replace('preview_mae','preview_peak5')
p.write_text(s)
