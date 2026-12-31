#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import math


def opacity_at(pc, view_time):
    opacity = pc.get_opacity
    time_opacity = pc.get_time_opacity
    view_time2 = view_time * (time_opacity.shape[1] - 1)
    x2 = math.ceil(view_time2)
    x1 = int(view_time2)
    y1 = time_opacity[:, x1]
    y2 = time_opacity[:, x2]
    offset = y1 + (view_time2 - x1) * (y2 - y1)
    opacity = opacity + offset[:, None]
    return opacity[:, 0]


def project(pc, cameras, side):
    """Calibrated pinhole projection. Return centers and covariance terms."""
    W = cameras[:, :3, :3]
    t = pc.get_xyz @ W.transpose(0, 2, 1) + cameras[:, None, :3, 3]
    ratio = t[..., :2] / t[..., 2:]
    mag = cameras[:, None, 3, :1] / t[..., 2:]
    uv = (side - 1) / 2 + ratio * cameras[:, None, 3, :1]
    J = np.empty((*ratio.shape, 3))
    J[..., :2] = np.eye(2)
    J[..., 2] = -ratio
    T = (mag[..., None] * J) @ W[:, None]
    def push(s):
        return T @ pc.get_covariance(np.array(s)) @ T.swapaxes(-1, -2)
    return uv, push([1, 0, 0]) + .3 * np.eye(2), push([0, 1, 1])


def prepare(scan, uv, axial, radial):
    """Build the acquisition state used by GaussianModel.fit."""
    from .acquisition import Acquisition, background_basis, scaffold_image

    side = scan['image'].shape[-1]
    knots = scan['knots']
    time = scan['time']
    index = np.clip(np.searchsorted(knots, time, side='right') - 1, 0, len(knots)-2)
    fraction = (time-knots[index])/(knots[index+1]-knots[index])
    interpolation = np.column_stack((index, 1.0-fraction, fraction))
    footprint = np.stack([
        scaffold_image(centers, along, across, scan['branch'], side)
        for centers, along, across in zip(uv, axial, radial)
    ])
    return Acquisition(uv, axial, radial, interpolation, footprint, background_basis(side))
