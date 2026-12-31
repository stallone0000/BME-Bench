import math
import torch
from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)

from cbct4d.gaussian.gaussian_model import GaussianModel
from cbct4d.dataset.cameras import Camera


def query(
    pc: GaussianModel,
    center,
    nVoxel,
    sVoxel,
    scaling_modifier=1.0,
    t_or_idx=None,
    compute_cov3D_python=False,
    debug=False,
):
    """Voxelize either the reference volume (t_or_idx=None) or deformed volume at t_or_idx."""
    voxel_settings = GaussianVoxelizationSettings(
        scale_modifier=float(scaling_modifier),
        nVoxel_x=int(nVoxel[0]),
        nVoxel_y=int(nVoxel[1]),
        nVoxel_z=int(nVoxel[2]),
        sVoxel_x=float(sVoxel[0]),
        sVoxel_y=float(sVoxel[1]),
        sVoxel_z=float(sVoxel[2]),
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        prefiltered=False,
        debug=bool(debug),
    )
    voxelizer = GaussianVoxelizer(voxel_settings=voxel_settings)

    means3D = pc.get_xyz
    density = pc.get_density
    scales = None
    rotations = None
    cov3D_precomp = None

    if t_or_idx is not None:
        if pc.bspline and pc.unified:
            means3D, jacobians = pc.deformation(means3D, t_or_idx)
            density = density / torch.linalg.det(jacobians)[:, None]
            cov3D_precomp, scales = pc.get_covariance(scaling_modifier, jacobians, returnEigen=True)
            cov3D_precomp = cov3D_precomp.contiguous()
            scales = scales.contiguous()
            rotations = None
        else:
            delta = pc.deformation(means3D, t_or_idx)
            means3D = means3D + delta[:, :3]
            scales = pc.scaling_activation(pc._scaling + delta[:, 3:6])
            rotations = pc.rotation_activation(pc._rotation + delta[:, 6:], dim=-1)
    elif compute_cov3D_python:
        cov3D_precomp, scales = pc.get_covariance(scaling_modifier, None, returnEigen=True)
        cov3D_precomp = cov3D_precomp.contiguous()
        scales = scales.contiguous()
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    vol_pred, radii = voxelizer(
        means3D=means3D.contiguous(),
        opacities=density.contiguous(),
        scales=scales.contiguous() if scales is not None else None,
        rotations=rotations.contiguous() if rotations is not None else None,
        cov3D_precomp=cov3D_precomp,
    )
    return {"vol": vol_pred, "radii": radii}


def query_with_motion(
    pc: GaussianModel,
    center,
    nVoxel,
    sVoxel,
    timestamps,
    scaling_modifier=1.0,
    debug=False,
):
    """Query dynamic 4D volumes across a sequence of physical timestamps."""
    vols = []
    for t in timestamps:
        pkg = query(
            pc,
            center,
            nVoxel,
            sVoxel,
            scaling_modifier=scaling_modifier,
            t_or_idx=float(t),
            debug=debug,
        )
        vols.append(pkg["vol"])
    return torch.stack(vols, dim=0)


def render(
    viewpoint_camera: Camera,
    pc: GaussianModel,
    scaling_modifier=1.0,
    stage="fine",
    compute_cov3D_python=False,
    debug=False,
):
    """Render an X-ray cone-beam or parallel-beam projection with CUDA rasterization."""
    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device=pc.get_xyz.device
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    mode = viewpoint_camera.mode
    if mode == 0:
        tanfovx = 1.0
        tanfovy = 1.0
    elif mode == 1:
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    else:
        raise ValueError("Unsupported mode!")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        scale_modifier=float(scaling_modifier),
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        prefiltered=False,
        mode=int(viewpoint_camera.mode),
        debug=bool(debug),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    density = pc.get_density
    scales_deformed = pc.get_scaling
    rotations_deformed = pc.get_rotation
    jacobians = None

    if "coarse" in stage:
        means3D_deformed = means3D
    elif "fine" in stage:
        if pc.bspline and pc.unified:
            means3D_deformed, jacobians = pc.deformation(means3D, viewpoint_camera.t)
            density = density / torch.linalg.det(jacobians)[:, None]
        else:
            delta = pc.deformation(means3D, viewpoint_camera.t)
            means3D_deformed = means3D + delta[:, :3]
            scales_deformed = pc.scaling_activation(pc._scaling + delta[:, 3:6])
            rotations_deformed = pc.rotation_activation(pc._rotation + delta[:, 6:], dim=-1)
    else:
        raise ValueError("Unsupported stage!")

    cov3D_precomp = None
    if compute_cov3D_python:
        scales_deformed = None
        rotations_deformed = None
        cov3D_precomp = pc.get_covariance(scaling_modifier, jacobians).contiguous()

    rendered_image, radii = rasterizer(
        means3D=means3D_deformed.contiguous(),
        means2D=means2D,
        opacities=density.contiguous(),
        scales=scales_deformed.contiguous() if scales_deformed is not None else None,
        rotations=rotations_deformed.contiguous() if rotations_deformed is not None else None,
        deformJacobians=jacobians.contiguous() if jacobians is not None else None,
        cov3D_precomp=cov3D_precomp,
    )
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }
