def tag_readout(phantom, vol_ref, centers, angles, ts, actual_mm, spec):
    """Synthetic single-view QA feature localizer. Only noisy panel positions leave here."""
    rng = np.random.default_rng(spec.seed + 937)
    # Stratification keeps the mobile phantom instrumented throughout the material.
    from scipy.stats import qmc
    candidates = qmc.Sobol(3, scramble=True, seed=spec.seed).random_base2(12)
    ijk = (candidates * phantom.n_voxel).astype(int)
    selected = ijk[vol_ref[tuple(ijk.T)] > 0.002][:256]
    ref = torch.as_tensor(centers[tuple(selected.T)], device=phantom.device)
    disp, _ = phantom.displacement_and_jacobian(ref, ts)
    world = (ref + disp).cpu().numpy() / phantom.scene_scale
    poses = np.stack([angle2pose(spec.dso_mm, theta) for theta in angles])
    cam = (world - poses[:, None, :3, 3]) @ poses[:, :3, :3]
    uv = spec.dsd_mm * cam[..., :2] / cam[..., 2:]
    uv -= actual_mm[:, None] * np.array([1., -1.])
    visible = np.all(abs(uv) < np.array(spec.n_detector) * spec.d_detector_mm / 2, axis=-1)
    visible &= rng.random(visible.shape) > 0.12
    uv += rng.normal(size=uv.shape) * 0.48
    uv += rng.normal(size=uv.shape) * 8.0 * (rng.random(visible.shape) < 0.025)[..., None]
    uv[~visible] = 0
    return uv.astype(np.float32), visible


