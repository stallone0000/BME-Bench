"""Upgraded differentiable Gaussian renderer with exact alpha-normalized metric depth and semantic features."""

from __future__ import annotations

import math
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.flexible_deform_model import GaussianModel
from utils.sh_utils import eval_sh


def render_flow(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    override_color: torch.Tensor | None = None,
    include_feature: bool = False,
    use_deform: bool = True,
):
    """Render RGB, exact alpha-normalized differentiable metric depth, accumulated opacity,
    and alpha-normalized 3-channel semantic features via native CUDA GaussianRasterizer.
    """
    device = pc.get_xyz.device
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device=device) + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    viewmatrix = viewpoint_camera.world_view_transform.to(device)
    projmatrix = viewpoint_camera.full_proj_transform.to(device)
    campos = viewpoint_camera.camera_center.to(device)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewmatrix,
        projmatrix=projmatrix,
        sh_degree=pc.active_sh_degree,
        campos=campos,
        prefiltered=False,
        debug=getattr(pipe, "debug", False),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    ori_time = torch.tensor(float(viewpoint_camera.time), dtype=torch.float32, device=device)
    means2D = screenspace_points
    opacity_raw = pc._opacity
    scales = pc._scaling
    rotations = pc._rotation
    deformation_point = pc._deformation_table

    color_delta = None
    opacity_gate = None

    if use_deform:
        if include_feature:
            language_feature = pc.get_language_feature
            res = pc.deformation(
                means3D[deformation_point],
                scales[deformation_point],
                rotations[deformation_point],
                ori_time,
                lang_fea=language_feature[deformation_point],
                subset_mask=deformation_point,
                return_aux=True,
            )
            means3D_deform, scales_deform, rotations_deform, lang_deform, opacity_gate_sub, color_delta_sub = res
            language_feature_final = language_feature.clone()
            language_feature_final[deformation_point] = lang_deform
            if opacity_gate_sub is not None:
                opacity_gate = torch.ones_like(opacity_raw)
                opacity_gate[deformation_point] = opacity_gate_sub
            if color_delta_sub is not None:
                color_delta = torch.zeros((means3D.shape[0], 3), device=device, dtype=means3D.dtype)
                color_delta[deformation_point] = color_delta_sub
        else:
            means3D_deform, scales_deform, rotations_deform = pc.deformation(
                means3D[deformation_point],
                scales[deformation_point],
                rotations[deformation_point],
                ori_time,
                subset_mask=deformation_point,
            )
    else:
        if include_feature:
            language_feature_final = pc.get_language_feature
        means3D_deform = means3D[deformation_point]
        scales_deform = scales[deformation_point]
        rotations_deform = rotations[deformation_point]

    if deformation_point.all():
        means3D_final = means3D_deform
        rotations_final = rotations_deform
        scales_final = scales_deform
    else:
        means3D_final = means3D.clone()
        rotations_final = rotations.clone()
        scales_final = scales.clone()
        means3D_final[deformation_point] = means3D_deform
        rotations_final[deformation_point] = rotations_deform
        scales_final[deformation_point] = scales_deform

    scales_final = pc.scaling_activation(scales_final.clamp(min=-3.0, max=2.2))
    rotations_final = pc.rotation_activation(rotations_final)
    opacity = pc.opacity_activation(opacity_raw)
    if opacity_gate is not None:
        opacity = opacity * opacity_gate

    shs = None
    colors_precomp = None
    use_color_delta = color_delta is not None and getattr(pc, "enable_color_time_delta", False)
    if override_color is None:
        if use_color_delta or getattr(pipe, "convert_SHs_python", False):
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = means3D_final - campos.unsqueeze(0)
            dir_pp_norm = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp(min=1e-6)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_norm)
            rgb_pc = sh2rgb + 0.5
            if use_color_delta:
                rgb_pc = rgb_pc + color_delta
            colors_precomp = torch.clamp(rgb_pc, 0.0, 1.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    rendered_image, radii, raw_depth = rasterizer(
        means3D=means3D_final,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales_final,
        rotations=rotations_final,
        cov3D_precomp=None,
    )

    # Differentiable camera-space Z depth + exact accumulated alpha (1 - T_final)
    # Using viewmatrix (transposed w2c): p_cam_z = p_w @ viewmatrix[:3, 2] + viewmatrix[3, 2]
    z_cam = (means3D_final @ viewmatrix[:3, 2:3] + viewmatrix[3, 2:3]).clamp(min=1.0)
    aux_feats = torch.cat([z_cam, torch.ones_like(z_cam), torch.zeros_like(z_cam)], dim=-1)
    bg_zero = torch.zeros(3, dtype=torch.float32, device=device)
    raster_settings_zero = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_zero,
        scale_modifier=scaling_modifier,
        viewmatrix=viewmatrix,
        projmatrix=projmatrix,
        sh_degree=0,
        campos=campos,
        prefiltered=False,
        debug=getattr(pipe, "debug", False),
    )
    rasterizer_zero = GaussianRasterizer(raster_settings=raster_settings_zero)
    aux_img, _, _ = rasterizer_zero(
        means3D=means3D_final,
        means2D=means2D,
        shs=None,
        colors_precomp=aux_feats,
        opacities=opacity,
        scales=scales_final,
        rotations=rotations_final,
        cov3D_precomp=None,
    )
    alpha_map = aux_img[1:2].clamp(0.0, 1.0)
    expected_depth = aux_img[0:1] / alpha_map.clamp(min=1e-3)
    # Alpha-normalize rendered RGB where coverage is moderate to eliminate dark pinhole bleeding
    rendered_image_norm = rendered_image / alpha_map.clamp(min=0.25)

    out = {
        "render": rendered_image_norm.clamp(0.0, 1.0),
        "render_raw": rendered_image,
        "depth": expected_depth,
        "raw_depth": raw_depth,
        "alpha": alpha_map,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }

    if include_feature:
        rendered_lang_raw, _, _ = rasterizer_zero(
            means3D=means3D_final,
            means2D=means2D,
            shs=None,
            colors_precomp=language_feature_final,
            opacities=opacity,
            scales=scales_final,
            rotations=rotations_final,
            cov3D_precomp=None,
        )
        # Alpha-normalize semantic features so partial background transmittance never shrinks latent vectors
        out["render_lang"] = rendered_lang_raw / alpha_map.clamp(min=1e-3)
        out["render_lang_raw"] = rendered_lang_raw

    return out
