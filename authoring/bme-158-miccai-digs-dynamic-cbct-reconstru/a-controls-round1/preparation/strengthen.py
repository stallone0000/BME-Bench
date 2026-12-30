from pathlib import Path
import sys
t=Path(sys.argv[1])
p=t/'tests/verify_suite.py'
s=p.read_text().replace('    eigv = torch.linalg.eigvalsh(cov3d).clamp_min(1e-10).sqrt().contiguous()', '''    # Limit eigensolver scratch across large splat batches without partitioning the image.
    eigv = torch.cat([torch.linalg.eigvalsh(batch) for batch in cov3d.split(512)])
    eigv = eigv.clamp_min(1e-10).sqrt().contiguous()''')
s=s.replace('ts_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:','ts_np: np.ndarray, neutral=False) -> Tuple[np.ndarray, np.ndarray, int]:')
s=s.replace('        return orig_forward(self, points, ctrl_grid)','''        if neutral:
            ctrl_grid = torch.zeros_like(ctrl_grid)
        return orig_forward(self, points, ctrl_grid)''')
s=s.replace('        eps = 1e-3\n        K_fd = np.zeros_like(K_an)', '''        # A token call followed by an unrelated motion model cannot satisfy this intervention.
        neutral_u, neutral_K, ncalls = _eval_deform_with_ffd_probe(out_dir, fd_pts, fd_ts, neutral=True)
        if (ncalls <= 0 or np.max(np.abs(neutral_u)) > 1e-5 or
                np.max(np.abs(neutral_K - np.eye(3))) > 1e-5):
            failures.append("Zero FFD controls did not restore the identity map through FFD.forward")
        eps = 1e-3
        K_fd = np.zeros_like(K_an)''')
s=s.replace('        ffd_all_ok = all(c.get("metrics", {}).get("ffd_calls", 0) > 0 for c in regime_cases if "metrics" in c)','        ffd_all_ok = all(c.get("metrics", {}).get("ffd_calls", 0) > 0 for c in regime_cases)')
s=s.replace('import resource\n','')
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('No dummy calls.', 'No dummy calls. On the same FD probes, replacing all lattices passed to `FFD.forward` by zeros must restore zero displacement and identity Jacobians within maximum component error 1e-5.').replace('The FFD spatial finite-difference check in the public smoke uses a world step of 1e-3.', 'The FFD spatial finite-difference check in the public smoke uses a world step of 1e-3 and requires relative Frobenius error < 1e-3.').replace('two independent residual signals','two residual signals').replace('trilinearly separable','tensor-product').replace('These are accounting limits, not a measurement of simultaneous whole-system residency.', 'This accounting estimate differs from simultaneous system residency.').replace('relative Frobenius error vs central FD','relative Frobenius error vs central FD in smoke')
s=s.replace('input scan\'s training timestamps', 'input scan\'s training timestamps')
s=s.replace('monotonically increasing physical','strictly increasing physical')
s=s.replace('raw log readouts as specified in §4.', 'raw log readouts as specified in §4.')
s=s.replace('The clean reference ray integrals use trilinear volume sampling with zero exterior.', 'The clean reference ray integrals use trilinear volume sampling with zero exterior. Each uses 160 equally spaced samples including both endpoints at source distances DSO ± (half the volume diagonal + 0.05) in normalized world units, summed with weight equal to the sample spacing in mm.')
s=s.replace('two intermittent single-pixel stripes','two intermittent single-pixel stripes').replace('up to 2% persistent defects','approximately 0–2% persistent defects')
s=s.replace('Maximum on each scan','Maximum on each scan')
p.write_text(s)
