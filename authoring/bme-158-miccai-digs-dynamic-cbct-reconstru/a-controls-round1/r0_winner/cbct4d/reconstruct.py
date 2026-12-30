"""Projection-driven dynamic cone-beam Gaussian reconstruction."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cbct4d.dataset import Scene
from cbct4d.ffd import FFD
from cbct4d.gaussian import GaussianModel, TemporalBSpline


def _median(values, dim):
    return values.sort(dim=dim).values.select(dim, (values.shape[dim] - 1) // 2)


def _stripes(images, scene_scale):
    """Find coherent readout artifacts perpendicular to the last axis."""
    width = images.shape[-1]
    masks = []
    for start in range(0, width, 32):
        index = torch.arange(start, min(width, start + 32), device=images.device)
        left = images.index_select(-1, (index - 1).clamp_min(0))
        right = images.index_select(-1, (index + 1).clamp_max(width - 1))
        residual = (images.index_select(-1, index) - (left + right) / 2) / scene_scale
        columns = residual.flatten(0, 1)
        bias = _median(columns, 0)
        mad = _median((columns - bias).abs(), 0)
        persistent = bias.abs() > 0.045 + 2.2 * mad
        view_bias = _median(residual, 1)
        view_mad = _median((residual - view_bias[:, None, :]).abs(), 1)
        transient = view_bias.abs() > 0.13 + 2.8 * view_mad
        masks.append(persistent | transient)
    return torch.cat(masks, dim=1)


def _projection_targets(cameras, scene_scale):
    """Find persistent detector defects from isolated spatial responses."""
    raw = torch.cat([camera.original_image for camera in cameras])
    height, width = raw.shape[-2:]
    stripe_u = _stripes(raw, scene_scale)[:, None, :]
    stripe_v = _stripes(raw.transpose(1, 2), scene_scale)[:, :, None]
    target = torch.empty_like(raw)
    valid = torch.empty_like(raw, dtype=torch.bool)
    for start in range(0, height, 32):
        stop = min(start + 32, height)
        pixels = raw[:, start:stop]
        rows = F.pad(pixels[:, None], (1, 1, 0, 0), mode="replicate")[:, 0]
        left, right = rows[..., :width], rows[..., 2:]
        index = torch.arange(start, stop, device=raw.device)
        above = raw.index_select(1, (index - 1).clamp_min(0))
        below = raw.index_select(1, (index + 1).clamp_max(height - 1))
        minimum_lr, maximum_lr = torch.minimum(left, right), torch.maximum(left, right)
        minimum_ab, maximum_ab = torch.minimum(above, below), torch.maximum(above, below)
        median = (torch.maximum(minimum_lr, minimum_ab) + torch.minimum(maximum_lr, maximum_ab)) / 2
        residual = (pixels - median) / scene_scale
        bias = _median(residual, 0)
        variation = _median((residual - bias).abs(), 0)
        isolated = (pixels - torch.maximum(maximum_lr, maximum_ab)) / scene_scale > 0.12
        isolated |= (torch.minimum(minimum_lr, minimum_ab) - pixels) / scene_scale > 0.12
        persistent = (bias.abs() > 0.065 + 2.8 * variation) & (isolated.float().mean(dim=0) > 0.42)
        masked_rows = stripe_v[:, start:stop]
        keep = torch.isfinite(pixels) & ~persistent & ~stripe_u & ~masked_rows
        # Single-view impulses have no corroborating response among their neighbors.
        keep &= ~((residual.abs() > 0.28 + 0.09 * median.abs() / scene_scale) & isolated)
        fill = torch.where(stripe_u, (left + right) / 2,
                           torch.where(masked_rows, (above + below) / 2, median))
        cleaned = torch.where(keep, pixels, fill)
        target[:, start:stop] = torch.nan_to_num(cleaned, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
        valid[:, start:stop] = keep
    return target, valid


def _voxel_points(n_voxel, size, origin):
    axes = [
        (torch.arange(n, device=size.device) + 0.5) * (length / n) + center - length / 2
        for n, length, center in zip(n_voxel, size.unbind(), origin.unbind())
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


@torch.no_grad()
def _backproject(scene, cameras, target):
    """Distance-weighted ramp filtering followed by cone-beam backprojection."""
    cfg = scene.scanner_cfg
    device = target.device
    size = torch.tensor(cfg["sVoxel"], device=device)
    origin = torch.tensor(cfg["offOrigin"], device=device)
    shape = tuple(min(n, 72) for n in cfg["nVoxel"])
    points = _voxel_points(shape, size, origin).view(-1, 3)
    homogeneous = F.pad(points, (0, 1), value=1)
    height, width = target.shape[-2:]
    du, dv = cfg["dDetector"]
    dsd, dso = cfg["DSD"], cfg["DSO"]
    pad = max(8, width // 2)
    u = (torch.arange(width, device=device) - (width - 1) / 2) * du
    v = (torch.arange(height, device=device) - (height - 1) / 2) * dv
    offsets = torch.tensor(cfg["offDetector"], device=device)
    taper = torch.linspace(0, math.pi, pad + 1, device=device)[:-1].cos()
    taper = (1 - taper) / 2
    fft_size = 1 << (width + 2 * pad - 1).bit_length()
    freq = torch.fft.rfftfreq(fft_size, d=du, device=device)
    ramp = freq * (0.65 + 0.35 * torch.cos(2 * math.pi * du * freq))

    angles = np.unwrap(np.array([cam.angle for cam in cameras]))
    arc = np.abs(np.diff(angles))
    angle_weights = np.ones(len(cameras), dtype=np.float32)
    if len(cameras) > 1 and arc.mean() > 1e-6:
        ends = max(0.0, 2 * np.pi - np.abs(angles[-1] - angles[0]))
        endpoint = ends if ends < 2 * arc.mean() else arc.mean()
        angle_weights = (np.r_[endpoint, arc] + np.r_[arc, endpoint]) / 2
        angle_weights /= angle_weights.mean()

    volume = torch.zeros(len(points), device=device)
    coverage = torch.zeros_like(volume)
    for i, (camera, weight) in enumerate(zip(cameras, angle_weights)):
        if i % 8 == 0:
            views = slice(i, i + 8)
            cosine = dsd / (dsd**2 + (u + offsets[0, views, None])[:, None].square()
                            + (v - offsets[1, views, None])[:, :, None].square()).sqrt()
            # Continue truncated lines smoothly before filtering to limit edge ringing.
            padded = F.pad((target[views] * cosine)[:, None], (pad, pad, 0, 0), mode="replicate")[:, 0]
            padded[..., :pad] *= taper
            padded[..., -pad:] *= taper.flip(0)
            spectrum = torch.fft.rfft(padded, n=fft_size) * ramp
            filtered = torch.fft.irfft(spectrum, n=fft_size)[..., pad:pad + width]
        image = filtered[i % 8]
        clip = homogeneous @ camera.full_proj_transform
        depth = clip[:, 3].clamp_min(dso * 0.05)
        uv = clip[:, :2] / depth[:, None]
        values = F.grid_sample(image[None, None], uv.view(1, 1, -1, 2),
                               align_corners=False, padding_mode="border").view(-1)
        # Normalize by angular coverage for points only seen by part of the scan.
        feather = ((1 - uv.abs()) * uv.new_tensor((width, height)) / 5).clamp(0, 1)
        visibility = feather.prod(dim=-1) * weight
        volume += values * (dso / depth).square() * visibility
        coverage += visibility
    volume *= (math.pi * dsd / dso) / coverage.clamp_min(max(1, len(cameras) * 0.14))
    volume = volume.reshape(shape)
    return volume, size, origin


@torch.no_grad()
def _initialize_gaussians(volume, size, origin, generator, budget):
    """Place overlapping Gaussians in the attenuation support of the backprojection."""
    reference = volume.clamp_min(0)
    peak = reference.flatten().quantile(0.985).clamp_min(0.001)
    support = F.max_pool3d(reference[None, None], 5, stride=1, padding=2)[0, 0]
    occupancy = (support > peak * 0.16).float().mean().clamp(0.14, 1).item()
    pitch = float((size.prod().item() * occupancy / (budget * 0.92)) ** (1 / 3))
    shape = tuple(max(3, int(round(length / pitch))) for length in size.tolist())
    points = _voxel_points(shape, size, origin).reshape(-1, 3)
    spacing = size / size.new_tensor(shape)
    points += (torch.rand(points.shape, generator=generator, device=points.device) - 0.5) * spacing * 0.36

    def sample(field):
        # Grid sampling uses (z, y, x) coordinates for an [x, y, z] tensor.
        coordinates = (2 * (points - origin) / size).flip(-1).view(1, 1, 1, -1, 3)
        return F.grid_sample(field[None, None], coordinates, align_corners=False,
                             padding_mode="border").flatten()

    attenuation = sample(reference)
    priority = sample(support) / peak + 0.12 * attenuation / peak
    count = int((priority > 0.13).sum().clamp(min=min(100, len(points)), max=budget))
    selected = priority.topk(count, sorted=True).indices
    points = points[selected]
    attenuation = attenuation[selected].clamp(peak * 0.035, peak * 1.7)
    sigma = 0.68 * spacing
    density = attenuation[:, None] / ((2 * math.pi) ** 1.5 * (sigma / spacing).prod())
    if len(points) < 100:
        repeats = math.ceil(100 / len(points))
        points = points.repeat(repeats, 1)[:100]
        density = density.repeat(repeats, 1)[:100] / repeats
    gm = GaussianModel(scale_bound=(pitch * 0.14, pitch * 3.1))
    gm.create_from_pcd(points.cpu().numpy(), density.cpu().numpy())
    gm._scaling.copy_(gm.scaling_inverse_activation(sigma.expand_as(gm._scaling)))
    return gm, pitch, peak


def _temporal_design(spline, times, eye):
    basis = spline(times, eye)
    return basis - basis.mean(dim=0)


def _control_bound(grid, spacing):
    """Bound the gradient norm using convex hulls of derivative splines."""
    # d/dx of a uniform cubic spline is a quadratic spline over forward
    # differences. Each cell uses three edges along the differentiated axis
    # and four control points along the other two axes.
    components = []
    for axis, step in enumerate(spacing):
        edge_norm = grid.diff(dim=axis + 1).square().sum(dim=-1) / step**2
        kernel = tuple(3 if dim == axis else 4 for dim in range(3))
        components.append(F.max_pool3d(edge_norm[:, None], kernel, stride=1))
    return sum(components).amax().sqrt()


def _transform_axis(values, matrix, axis):
    return (values.movedim(axis, -1) @ matrix.T).movedim(-1, axis)


def _safe_motion_scale(grid, spacing):
    """Certify non-folding continuously in space and time."""
    # Frobenius norm <= .52 gives a global contraction of the displacement.
    # The log-det lower bound and the arithmetic mean bound on singular
    # values give determinant bounds of about .328 and 2.201 respectively.
    if _control_bound(grid, spacing).item() <= 0.52:
        return grid.new_ones(())

    # Convert each spatial spline cell to Bernstein form. Elevating the
    # quadratic derivative puts all three columns of grad(u) in the same
    # cubic basis, so each gradient is a convex combination of matrices.
    extract = grid.new_tensor(((1, 4, 1, 0), (0, 4, 2, 0), (0, 2, 4, 0), (0, 1, 4, 1))) / 6
    elevate = grid.new_tensor(((3, 0, 0), (1, 2, 0), (0, 2, 1), (0, 0, 3))) / 3
    cells = grid.unfold(1, 4, 1).unfold(2, 4, 1).unfold(3, 4, 1)
    for axis in (-3, -2, -1):
        cells = _transform_axis(cells, extract, axis)
    norm_sq = 0
    trace = 0
    for component, (axis, step) in enumerate(zip((-3, -2, -1), spacing)):
        gradient = _transform_axis(cells.diff(dim=axis), elevate, axis) * (3 / step)
        norm_sq = norm_sq + gradient.square().sum(dim=4)
        trace = trace + gradient.select(dim=4, index=component)
    radius = norm_sq.amax(dim=(-3, -2, -1)).sqrt()
    trace_min = trace.amin(dim=(-3, -2, -1))
    trace_max = trace.amax(dim=(-3, -2, -1))

    # For ||G||_F <= r < 1, the log-det series bounds
    # |log det(I+G) - tr(G)| by -log(1-r)-r. Each temporal spline segment
    # is itself a convex combination of adjacent controls. Bound the union
    # of their spatial gradient hulls before applying the series.
    radius = radius.unfold(0, 4, 1).amax(dim=-1)
    trace_min = trace_min.unfold(0, 4, 1).amin(dim=-1)
    trace_max = trace_max.unfold(0, 4, 1).amax(dim=-1)
    upper = 0.78 / radius.amax().clamp_min(0.78)

    def certified(scale):
        r = radius * scale
        remainder = -torch.log1p(-r) - r
        return ((trace_min * scale - remainder).amin() >= math.log(0.31)) & (
            (trace_max * scale + remainder).amax() <= math.log(2.47)
        )

    low = grid.new_zeros(())
    high = upper
    for _ in range(9):
        midpoint = (low + high) / 2
        good = certified(midpoint)
        low = torch.where(good, midpoint, low)
        high = torch.where(good, high, midpoint)
    return torch.where(certified(upper), upper, low)


def _fit(scene, cameras, target, valid, initializer, generator):
    from cbct4d._projection import ConeBeamProjection

    gm, pitch, peak = initializer
    project = ConeBeamProjection(cameras)
    cfg = scene.scanner_cfg
    extent = max(cfg["sVoxel"])
    spacing = [0.38 * extent / 2 / d for d in cfg["dVoxel"]]
    nt = len(cameras)
    intervals = min(24, max(4, round(nt / 2.55)))
    ffd = FFD(cfg["nVoxel"], cfg["dVoxel"], spacing, off_origin=cfg["offOrigin"]).cuda()
    time = TemporalBSpline(intervals + 1, 1).to(target.device)
    eye = torch.eye(time.nc, device=target.device)
    design = _temporal_design(time, scene.timestamps, eye)
    center = time(scene.timestamps, eye).mean(dim=0)
    difference = eye.diff(n=2, dim=0)
    # Equalize the sensitivity to smooth trajectories and damp temporal
    # directions that the acquisition timestamps leave poorly constrained.
    normal = design.T @ design + (0.36 * difference.T @ difference) + 0.18 * eye
    chol = torch.linalg.cholesky(normal)
    preconditioner = torch.linalg.solve_triangular(chol, eye, upper=False).T.contiguous()
    preconditioner *= math.sqrt(nt / intervals)
    rows = design @ preconditioner
    lattice = torch.nn.Parameter(torch.zeros(time.nc, *ffd.grid_dim, 3, device=target.device))

    groups = [
        {"params": [gm._density], "lr": 0.043},
        {"params": [gm._xyz], "lr": pitch * 0.078},
        {"params": [gm._scaling], "lr": 0.044},
        {"params": [gm._rotation], "lr": 0.018},
        {"params": [lattice], "lr": extent * 0.0040},
    ]
    optimizer = torch.optim.Adam(groups, fused=True)
    rates = [group["lr"] for group in groups]
    scale_samples = target.flatten()[::max(1, target.numel() // 65536)]
    target_scale = (1.04 * scale_samples.quantile(0.995)).clamp_min(1e-5)
    batch_size = min(5, max(2, nt // 12))
    # Larger batches in the static stage reduce view-aligned streaks.
    static_epochs = 14
    motion_epochs = 40 if nt >= 35 else 27
    anchor = gm.get_xyz.detach().clone()
    bound_interval = 5
    for epoch in range(static_epochs + motion_epochs):
        dynamic = epoch >= static_epochs
        elapsed = epoch - static_epochs
        if not dynamic:
            factor = 0.77 if epoch >= 8 else 1.0
            multipliers = (factor, factor, factor, factor, 0)
        else:
            progress = elapsed / max(1, motion_epochs - 1)
            decay = 0.22 + 0.78 * (1 + math.cos(math.pi * progress)) / 2
            canonical_rate = 0.20 if elapsed < 7 else 0.67
            multipliers = (canonical_rate * decay,) * 4 + (decay,)
        for group, rate, multiplier in zip(optimizer.param_groups, rates, multipliers):
            group["lr"] = rate * multiplier

        order = torch.randperm(nt, generator=generator, device="cuda").tolist()
        for indices in (order[i:i + batch_size] for i in range(0, nt, batch_size)):
            optimizer.zero_grad(set_to_none=True)
            canonical = gm.get_xyz
            means = canonical.expand(len(indices), -1, -1)
            jac = None
            if dynamic:
                grids = (rows[indices] @ lattice.flatten(1)).reshape(-1, *ffd.grid_dim, 3)
                disp, jac = ffd._evaluate(canonical, grids)
                means = means + disp
            predictions = project(indices, means, gm.get_density, gm.get_scaling, gm.get_rotation, jac)
            residual = (predictions - target[indices]) / target_scale
            mask = valid[indices]
            residual = residual * mask
            # Pseudo-Huber data fidelity limits detector outliers. Include a
            # low-frequency term to track motion of larger anatomical structures.
            threshold = 0.036 if dynamic else 0.065
            robust = (torch.sqrt(residual.square() + threshold**2) - threshold).mean() * threshold
            low = F.avg_pool2d(residual[:, None], 3, stride=1, padding=1)
            loss = robust + 0.30 * low.square().mean()
            if dynamic:
                loss = loss + 0.021 * lattice.square().mean()
                loss = loss + 0.083 * sum(lattice.diff(n=2, dim=axis).square().mean()
                                         for axis in (1, 2, 3))
            loss = loss + 0.00009 * (canonical - anchor).square().mean() / pitch**2
            loss = loss + 0.0001 * (gm.get_density / peak).square().mean()
            loss.backward()
            optimizer.step()

        if dynamic and (elapsed % bound_interval == 0 or epoch == static_epochs + motion_epochs - 1):
            with torch.no_grad():
                controls = (preconditioner @ lattice.flatten(1)).reshape_as(lattice)
                centered = controls - (center @ controls.flatten(1)).reshape_as(controls[0])
                lattice.mul_(_safe_motion_scale(centered, ffd._spacing))

    controls = (preconditioner @ lattice.detach().flatten(1)).reshape_as(lattice)
    return gm, ffd, controls, center


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    """Fit and save the Gaussian template and continuous FFD from measured views."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        _reconstruct_scan(input_npz, output_dir, seed)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _reconstruct_scan(input_npz, output_dir, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scene = Scene(input_npz, data_device="cuda", shuffle=False)
    cameras = scene.getTrainCameras()
    if not cameras:
        raise ValueError("the scan must contain at least one projection")
    target, valid = _projection_targets(cameras, scene.scene_scale)
    volume, size, origin = _backproject(scene, cameras, target)
    budget = 7400 if len(cameras) >= 35 else 3700
    initializer = _initialize_gaussians(volume, size, origin, generator, budget)
    del volume
    with torch.enable_grad():
        gm, ffd, controls, center = _fit(scene, cameras, target, valid, initializer, generator)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        np.savez(
            output / "model.npz",
            xyz=gm.get_xyz.cpu().numpy(),
            density=gm.get_density.cpu().numpy(),
            scaling=gm.get_scaling.cpu().numpy(),
            rotation=gm.get_rotation.cpu().numpy(),
        )
        np.savez(
            output / "deform.npz",
            controls=controls.cpu().numpy(),
            temporal_mean=center.cpu().numpy(),
            n_voxel=ffd.n_voxel,
            d_voxel=ffd.d_voxel,
            grid_spacing=ffd.grid_spacing,
            off_origin=ffd.off_origin,
        )


@torch.no_grad()
def evaluate_deformation(model_dir, points_world, timestamps):
    """Evaluate the centered continuous displacement and spatial Jacobian on CUDA."""
    with np.load(Path(model_dir) / "deform.npz", allow_pickle=False) as state:
        ffd = FFD(state["n_voxel"], state["d_voxel"], state["grid_spacing"],
                  off_origin=state["off_origin"]).cuda()
        controls = torch.as_tensor(state["controls"], device="cuda")
        center = torch.as_tensor(state["temporal_mean"], device="cuda")
    times = torch.as_tensor(timestamps, dtype=torch.float32, device="cuda").reshape(-1)
    points = torch.as_tensor(points_world, dtype=torch.float32, device="cuda")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_world must have shape [P, 3]")
    n = len(controls)
    spline = TemporalBSpline(n - 3, 1).cuda()
    eye = torch.eye(n, device="cuda")
    grids = ((spline(times, eye) - center) @ controls.flatten(1)).reshape(
        len(times), *ffd.grid_dim, 3
    )
    disp = np.empty((len(times), len(points), 3), dtype=np.float32)
    jac = np.empty((len(times), len(points), 3, 3), dtype=np.float32)
    for i, grid in enumerate(grids):
        for start in range(0, len(points), 16384):
            end = min(start + 16384, len(points))
            delta, derivative = ffd(points[start:end], grid)
            disp[i, start:end] = delta.cpu().numpy()
            jac[i, start:end] = derivative.cpu().numpy()
    return disp, jac


def main():
    parser = argparse.ArgumentParser(description="Dynamic 4D cone-beam CT reconstruction")
    parser.add_argument("--input", required=True, help="Input CBCT scan (.npz)")
    parser.add_argument("--output", required=True, help="Output model directory")
    parser.add_argument("--seed", type=int, default=0, help="Seed for initialization and view sampling")
    args = parser.parse_args()
    reconstruct_scan(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
