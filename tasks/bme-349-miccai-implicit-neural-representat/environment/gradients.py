
import torch

def displacement_gradients(displacements, coords):
    """
    Calculates the gradients of displacement vectors with respect to coordinates.
    The third coordinate t is not used in the gradient calculation.
    displacements and coords must be linked in the computation graph, so torch autograd can compute gradients.
    Args:
        displacements: Tensor of shape [B, 2] containing displacement vectors (u_x, u_y)
        coords: Tensor of shape [B, 3] containing input coordinates (x, y, t)
    Returns:
        strain_tensor: Tensor of shape [B, 2, 2] containing the green-lagrange strain tensors
        deformation_gradient: Tensor of shape [B, 2, 2] containing the deformation gradient tensors
        displacement_gradient: Tensor of shape [B, 2, 2] containing the displacement gradient tensors
    """

    if not coords.requires_grad:
        coords.requires_grad_(True)

    batch_size = coords.shape[0]
    displacement_gradient = torch.zeros(batch_size, 2, 2, device=coords.device, dtype=coords.dtype)

    for displacement_component in range(2):
        selector = torch.zeros_like(displacements)
        selector[:, displacement_component] = 1.0

        # Compute ∂u_i/∂(x,y,t)
        grad_u_i = torch.autograd.grad(
            outputs=displacements,
            inputs=coords,
            grad_outputs=selector,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        # Store spatial gradients: ∂u_i/∂x and ∂u_i/∂y
        displacement_gradient[:, displacement_component] = grad_u_i[:, :2]

    identity = torch.eye(2, device=coords.device, dtype=coords.dtype).unsqueeze(0).expand(batch_size, -1, -1)
    deformation_gradient = identity + displacement_gradient  # F = I + ∇u
    strain = 0.5 * (deformation_gradient.transpose(1, 2) @ deformation_gradient - identity)  # E = 0.5 * (F^T F - I)

    return strain, deformation_gradient, displacement_gradient

import numpy as np

def xy_strain_to_rc(reference_points, xy_strains):
    """
    Convert strain tensors from Cartesian (x,y) to Radial-Circumferential (r,c) basis using a simple centroid vector method.
    Args:
        reference_points: [N, 2] landmark coordinates in (x,y) format
        xy_strains: [T, N, 2, 2] strain tensors in (x,y) basis
    Returns:
        strains_rc: [T, N, 2, 2] strain tensors in (r,c) basis
    """

    centroid = np.mean(reference_points, axis=0)

    radial_vectors = reference_points - centroid
    radial_bases = radial_vectors / np.linalg.norm(radial_vectors, axis=1, keepdims=True)

    circumferential_bases = np.zeros_like(radial_bases)
    circumferential_bases[:, 0] = -radial_bases[:, 1]  # -y
    circumferential_bases[:, 1] = radial_bases[:, 0]   # x

    R = np.stack((radial_bases, circumferential_bases), axis=-1)
    strains_rc = np.swapaxes(R, -1, -2) @ xy_strains @ R

    return strains_rc


