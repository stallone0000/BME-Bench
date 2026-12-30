from pathlib import Path
p=Path('tests/run_verifier.py')
s=p.read_text()
i=s.index('                # Chunked evaluation on moving ROI')
j=s.index('                det_gs_eval =', i)
chunk=s[i:j].replace('evaluate_deformation(out_dir, ', 'checked_field(')
s=s[:i]+'''                def checked_field(points, times):
                    u, K = evaluate_deformation(out_dir, points.copy(), times.copy())
                    for arr, tail in ((u, (3,)), (K, (3, 3))):
                        assert isinstance(arr, np.ndarray) and arr.dtype == np.float32
                        assert arr.shape == (len(times), len(points), *tail)
                        assert np.isfinite(arr).all()
                    return u, K

'''+chunk+'''                # A Gaussian, a moving voxel and a landmark obey the same field
                # regardless of batch composition or query ordering.
                times = [6, 1, 4, 1]
                pts_mix = np.concatenate((xyz[:32], mov_pts[:32], gt["tumor_centers_world"]))
                mixed_d, mixed_k = checked_field(pts_mix, ts_eval[times])
                separate_d = np.concatenate((pred_gs_disp_eval[:, :32],
                                             pred_mov_disp[:, :32], pred_tum_disp), axis=1)
                d_delta = float(np.max(np.abs(mixed_d - separate_d[times])))
                k_delta = float(np.max(np.abs(mixed_k[:, :32] - pred_gs_jac_eval[times, :32])))
                case_rec["metrics"]["mixed_query_max_abs"] = max(d_delta, k_delta)
                case_rec["checks"]["same_motion_field"] = max(d_delta, k_delta) <= 1e-5

''' +s[j:]
s=s.replace('    assert d_o.shape', '    assert d_o.dtype == np.float32 and k_o.dtype == np.float32\n    assert d_o.shape')
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('Gauge probes use up to 128 moving voxels.', '''Gauge probes use up to 128 moving voxels.
- Batch consistency applies to unordered and repeated times. At volume time indices [6,1,4,1] (zero based), a mixed batch of the first 32 Gaussian centers, up to 32 moving voxels and the landmarks must agree with separate evaluations to maximum absolute component error ≤ 1e-5 for all displacements and for the Gaussian Jacobians.''')
s=s.replace('After live replay for each scan,','For each scan that passes its live gate,').replace('the reconstruction cube lies in $[-1, 1]^3$ (centered at `offOrigin_w`)','the longest side of the reconstruction box spans two units about `offOrigin_w`')
s=s.replace('The integrated renderer\'s two covariance paths','The integrated renderer\'s two covariance paths')
p.write_text(s)
