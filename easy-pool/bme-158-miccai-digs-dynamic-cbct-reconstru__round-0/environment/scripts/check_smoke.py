"""Minimal public smoke check for cbct4d interface, CUDA backend, FFD Jacobian, and schema.

Note: Passing this smoke script checks only basic API/format/CUDA/Jacobian correctness on a
tiny synthetic scan; it does not cover the hidden clinical stress regimes.
"""
import os
import subprocess
import sys
import tempfile
import numpy as np
import torch


def check_ffd_unit():
    from cbct4d.ffd import FFD

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_vox = [32, 32, 32]
    d_vox = [2.0 / 32.0] * 3
    spacing = [8.0, 8.0, 8.0]
    ffd = FFD(n_vox, d_vox, spacing, n_channels=3, return_jacobian=True).to(device)
    gx, gy, gz = ffd.grid_dim
    assert (gx, gy, gz) == (7, 7, 7), f"Unexpected grid_dim {ffd.grid_dim}"

    torch.manual_seed(7)
    ctrl = (0.08 * torch.randn(gx, gy, gz, 3, device=device)).requires_grad_(True)
    pts = (torch.rand(24, 3, device=device) * 1.4 - 0.7).requires_grad_(True)

    disp, K = ffd(pts, ctrl)
    assert disp.shape == (24, 3), f"Expected disp (24, 3), got {tuple(disp.shape)}"
    assert K.shape == (24, 3, 3), f"Expected K (24, 3, 3), got {tuple(K.shape)}"
    assert torch.isfinite(disp).all() and torch.isfinite(K).all()

    # Check backward autograd through both disp and K
    loss = disp.pow(2).sum() + (K - torch.eye(3, device=device)).pow(2).sum()
    loss.backward()
    assert ctrl.grad is not None and torch.isfinite(ctrl.grad).all() and ctrl.grad.norm().item() > 0
    assert pts.grad is not None and torch.isfinite(pts.grad).all() and pts.grad.norm().item() > 0

    # Check analytical Jacobian against central finite differences
    eps = 1e-3
    K_fd = torch.zeros_like(K)
    with torch.no_grad():
        for j in range(3):
            step = torch.zeros(1, 3, device=device)
            step[0, j] = eps
            dp, _ = ffd(pts + step, ctrl)
            dm, _ = ffd(pts - step, ctrl)
            K_fd[:, :, j] = (dp - dm) / (2.0 * eps)
        K_fd = K_fd + torch.eye(3, device=device).unsqueeze(0)
    rel_err = ((K.detach() - K_fd).norm() / K_fd.norm()).item()
    assert rel_err < 1e-3, f"Analytical Jacobian mismatch vs FD: rel_err={rel_err:.6f}"
    print(f"[PASS] FFD unit + autograd + analytical Jacobian check (rel_err={rel_err:.2e})")


def check_gaussian_model_integration():
    from cbct4d.dataset import Scene
    from cbct4d.gaussian import GaussianModel, render, query

    smoke_path = "/workspace/smoke_data/smoke_scan.npz"
    scene = Scene(smoke_path, data_device="cuda", shuffle=False)
    cams = scene.getTrainCameras()
    gm = GaussianModel(scale_bound=(0.02, 0.20))
    pts = np.random.RandomState(0).uniform(-0.5, 0.5, size=(64, 3)).astype(np.float32)
    dens = np.full((64, 1), 0.01, dtype=np.float32)
    gm.create_from_pcd(pts, dens, device="cuda")
    gm.setup_v_grid(scene.scanner_cfg, [8, 8, 8], num_rank=2, unified=True, bspline=True)
    gm.setup_t_grid(len(cams), 4, num_rank=2, train_timestamps=scene.timestamps)

    pkg = render(cams[0], gm, stage="fine")
    assert pkg["render"].shape == (1, cams[0].image_height, cams[0].image_width)
    assert torch.isfinite(pkg["render"]).all()
    q = query(gm, scene.scanner_cfg["offOrigin"], [32, 32, 32], scene.scanner_cfg["sVoxel"], t_or_idx=float(cams[0].t))
    assert q["vol"].shape == (32, 32, 32) and torch.isfinite(q["vol"]).all()
    print("[PASS] GaussianModel + CUDA render/query integration check")


def check_cli_smoke():
    from cbct4d.reconstruct import evaluate_deformation

    smoke_path = "/workspace/smoke_data/smoke_scan.npz"
    data = np.load(smoke_path, allow_pickle=False)
    ts_train = data["timestamps"].astype(np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            sys.executable, "-m", "cbct4d.reconstruct",
            "--input", smoke_path,
            "--output", tmpdir,
            "--seed", "0",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            raise RuntimeError(f"CLI failed with exit code {res.returncode}")

        model_path = os.path.join(tmpdir, "model.npz")
        assert os.path.isfile(model_path), f"Missing {model_path}"
        m = np.load(model_path, allow_pickle=False)
        for key in ("xyz", "density", "scaling", "rotation"):
            assert key in m, f"Missing key '{key}' in model.npz"
            assert np.isfinite(m[key]).all(), f"Non-finite values in '{key}'"

        n_g = m["xyz"].shape[0]
        assert 100 <= n_g <= 8000, f"Gaussian count {n_g} outside [100, 8000]"
        assert m["xyz"].shape == (n_g, 3)
        assert m["density"].shape == (n_g, 1) and float(m["density"].min()) >= 0.0
        assert m["scaling"].shape == (n_g, 3) and float(m["scaling"].min()) > 0.0
        assert m["rotation"].shape == (n_g, 4)
        qnorm = np.linalg.norm(m["rotation"], axis=-1)
        assert np.allclose(qnorm, 1.0, atol=1e-3), f"Unnormalized quaternions: range [{qnorm.min()}, {qnorm.max()}]"

        pts = np.array([[0.0, 0.0, 0.0], [-0.25, 0.05, -0.10], [0.20, 0.10, 0.15]], dtype=np.float32)
        disp, jac = evaluate_deformation(tmpdir, pts, ts_train)
        assert disp.shape == (len(ts_train), 3, 3)
        assert jac.shape == (len(ts_train), 3, 3, 3)
        assert np.isfinite(disp).all() and np.isfinite(jac).all()

        # Check zero-temporal-mean gauge
        mean_disp = np.linalg.norm(disp.mean(axis=0), axis=-1).max()
        assert mean_disp < 5e-3, f"Zero-temporal-mean gauge violated: max mean disp = {mean_disp:.5f} world units"

        # Check non-folding
        dets = np.linalg.det(jac)
        assert float(dets.min()) > 0.25, f"Folding detected in smoke output: min det(K) = {dets.min():.4f}"
        print(
            f"[PASS] CLI + model.npz + evaluate_deformation smoke check "
            f"(N_g={n_g}, mean_disp={mean_disp:.2e}, detK=[{dets.min():.3f}, {dets.max():.3f}])"
        )


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA GPU is required"
    check_ffd_unit()
    check_gaussian_model_integration()
    check_cli_smoke()
    print("ALL PUBLIC SMOKE CHECKS PASSED.")
