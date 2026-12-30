"""Packed CPU mesh backend and field interpolation."""
from pathlib import Path
from typing import List
import numpy as np
import torch
from torch import nn


class Meshes:
    def __init__(self, verts, faces):
        self.v, self.f = verts[0], faces[0]
        pairs = self.f[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        a, b = pairs.sort(1).values.T
        keys, inv = torch.unique(a * len(self.v) + b, return_inverse=True)
        self.e = torch.stack([keys // len(self.v), keys % len(self.v)], dim=1)
        self.fe = inv.reshape(-1, 3)

    def verts_packed(self):
        return self.v

    def faces_packed(self):
        return self.f

    def edges_packed(self):
        return self.e

    def faces_packed_to_edges_packed(self):
        return self.fe


class Subdivision():
    def __init__(self,
                 mesh: Meshes, num_layers: int,
                 mesh_label: torch.LongTensor=None,
                 allow_subdiv_faces: List[torch.LongTensor]=[None, None]
                 ) -> list:

        self.faces_levels = []
        self.labels_levels = []
        for l in range(num_layers):
            new_faces = self.subdivide_faces_fn(mesh, allow_subdiv_faces[l])
            self.faces_levels.append(new_faces)
            verts = mesh.verts_packed()
            edges = mesh.edges_packed()
            new_verts = verts[edges].mean(dim=1)
            new_verts = torch.cat([verts, new_verts], dim=0)
            mesh = Meshes(verts=[new_verts], faces=[new_faces])

            mesh_label = torch.cat([mesh_label, mesh_label[edges].max(dim=1).values], dim=0)
            self.labels_levels.append(mesh_label)

    def subdivide_faces_fn(self, mesh: Meshes, allow_subdiv_faces: torch.LongTensor=None):
        verts_packed = mesh.verts_packed()
        faces_packed = mesh.faces_packed()
        faces_packed_to_edges_packed = (
            verts_packed.shape[0] + mesh.faces_packed_to_edges_packed()
        )
        if allow_subdiv_faces is not None:
            faces_packed = faces_packed[allow_subdiv_faces]
            faces_packed_to_edges_packed = faces_packed_to_edges_packed[allow_subdiv_faces]

        f0 = torch.stack([
            faces_packed[:, 0],                     # 0
            faces_packed_to_edges_packed[:, 2],     # 3
            faces_packed_to_edges_packed[:, 1],     # 4
        ], dim=1)
        f1 = torch.stack([
            faces_packed[:, 1],                     # 1
            faces_packed_to_edges_packed[:, 0],     # 5
            faces_packed_to_edges_packed[:, 2],     # 3
        ], dim=1)
        f2 = torch.stack([
            faces_packed[:, 2],                     # 2
            faces_packed_to_edges_packed[:, 1],     # 4
            faces_packed_to_edges_packed[:, 0],     # 5
        ], dim=1)
        f3 = faces_packed_to_edges_packed           # 5, 4, 3

        subdivided_faces_packed = torch.cat([f0, f1, f2, f3], dim=0)

        if allow_subdiv_faces is not None:
            subdivided_faces_packed = torch.cat(
                [mesh.faces_packed()[~allow_subdiv_faces], subdivided_faces_packed], dim=0
            )

        return subdivided_faces_packed


class LocalMeshWarper(nn.Module):
    """
    Network component for applying local offset warping to mesh vertices based on distance fields.
    This implements the local offset stage from the mesh warping pipeline.
    """
    def __init__(self, num_iterations: int = 30):
        super().__init__()
        self.num_iterations = num_iterations

    def sample_gradient_field(self, direction, mesh_vertices):
        """
        Manual trilinear interpolation for gradient field sampling with torch.gradient compatibility.

        Replaces F.grid_sample to maintain differentiability through torch.gradient operations.
        Implements padding_mode="zeros" behavior for out-of-bounds coordinates.

        Args:
            direction: [B, C, H, W, D] - gradient field with channels [dH, dW, dD]
            mesh_vertices: [B, N, 3] - vertex positions in NDC coordinates [X, Y, Z]

        Returns:
            sampled_directions: [B, N, 3] - interpolated vectors in [dX, dY, dZ] order
        """
        B, C, H, W, D = direction.shape
        N = mesh_vertices.shape[1]

        # Step 1: Convert NDC [-1,1] to continuous volume indices [0,size-1]
        indices = (mesh_vertices + 1) * torch.tensor([D-1, W-1, H-1], device=mesh_vertices.device) / 2

        # Check for out-of-bounds vertices (padding_mode="zeros")
        out_of_bounds = (mesh_vertices < -1).any(dim=-1) | (mesh_vertices > 1).any(dim=-1)  # [B, N]

        # Step 2: Extract floor indices and interpolation weights
        indices_floor = torch.floor(indices).long()
        indices_floor[..., 0] = torch.clamp(indices_floor[..., 0], 0, D-1)
        indices_floor[..., 1] = torch.clamp(indices_floor[..., 1], 0, W-1)
        indices_floor[..., 2] = torch.clamp(indices_floor[..., 2], 0, H-1)

        indices_ceil = indices_floor + 1
        indices_ceil[..., 0] = torch.clamp(indices_ceil[..., 0], 0, D-1)
        indices_ceil[..., 1] = torch.clamp(indices_ceil[..., 1], 0, W-1)
        indices_ceil[..., 2] = torch.clamp(indices_ceil[..., 2], 0, H-1)

        weights = indices - indices_floor.float()

        # Step 3: Extract indices and weights
        d0, w0, h0 = indices_floor[..., 0], indices_floor[..., 1], indices_floor[..., 2]
        d1, w1, h1 = indices_ceil[..., 0], indices_ceil[..., 1], indices_ceil[..., 2]
        wd, ww, wh = weights[..., 0], weights[..., 1], weights[..., 2]

        # Step 4: Efficient trilinear interpolation per batch
        result = torch.zeros(B, N, C, device=direction.device, dtype=direction.dtype)

        for b in range(B):
            # Sample 8 corners for batch b [N, C]
            c000 = direction[b, :, h0[b], w0[b], d0[b]].T
            c001 = direction[b, :, h0[b], w0[b], d1[b]].T
            c010 = direction[b, :, h0[b], w1[b], d0[b]].T
            c011 = direction[b, :, h0[b], w1[b], d1[b]].T
            c100 = direction[b, :, h1[b], w0[b], d0[b]].T
            c101 = direction[b, :, h1[b], w0[b], d1[b]].T
            c110 = direction[b, :, h1[b], w1[b], d0[b]].T
            c111 = direction[b, :, h1[b], w1[b], d1[b]].T

            # Trilinear interpolation: lerp(lerp(lerp(edges, D), W), H)
            wd_b, ww_b, wh_b = wd[b][:, None], ww[b][:, None], wh[b][:, None]

            # Interpolate along D dimension
            c00 = c000 * (1 - wd_b) + c001 * wd_b
            c01 = c010 * (1 - wd_b) + c011 * wd_b
            c10 = c100 * (1 - wd_b) + c101 * wd_b
            c11 = c110 * (1 - wd_b) + c111 * wd_b

            # Interpolate along W dimension
            c0 = c00 * (1 - ww_b) + c01 * ww_b
            c1 = c10 * (1 - ww_b) + c11 * ww_b

            # Interpolate along H dimension
            result[b] = c0 * (1 - wh_b) + c1 * wh_b

            # Apply padding_mode="zeros" for out-of-bounds vertices
            result[b][out_of_bounds[b]] = 0.0

        # Step 5: Reorder channels from [dH, dW, dD] to [dX, dY, dZ]
        sampled_directions = result[..., [2, 1, 0]]

        return sampled_directions


def rest_mesh():
    lines = (Path(__file__).parents[1] / 'heart.obj').read_text().splitlines()
    data = np.array([s.split()[1:] for s in lines if s.startswith('v ')], float)
    faces = torch.tensor(np.array([s.split()[1:] for s in lines if s.startswith('f ')], int) - 1)
    xyz = torch.tensor(data[:, [0, 2, 1]] * [53., -53., 56.])
    colors = data[:, 3:] * 255
    COLOR_MAPPING = {
        (1, 0, 0): 0,   # LV-ENDO
        (0, 1, 0): 1,   # RV-ENDO
        (0, 0, 1): 2,   # LV-EPI
        (1, 1, 0): 3,   # RV-EPI
        (1, 0, 1): 4,   # MV & AAV
        (0, 1, 1): 5,   # TV
        (1, 1, 1): 6,   # PV
        (0, 0, 0): 7,   # LEAVE OUT
    }

    vert_label = colors
    vert_label = np.where(vert_label <= 85, 0, 1)
    labels = torch.tensor([COLOR_MAPPING[tuple(c)] for c in vert_label])
    mesh = Meshes([xyz], [faces])
    hierarchy = Subdivision(mesh, 2, labels)
    for f in hierarchy.faces_levels:
        edges = mesh.edges_packed()
        xyz = torch.cat([xyz, xyz[edges].mean(dim=1)])
        mesh = Meshes([xyz], [f])
        i, j = torch.cat([mesh.e, mesh.e.flip(1)]).T
        deg_inv_sqrt = (torch.bincount(j) + 1.).double().pow(-0.5)
        norm = deg_inv_sqrt[i] * deg_inv_sqrt[j]
        for _ in range(2):
            message = norm[:, None] * (xyz[j] - xyz[i])
            xyz = xyz + .35 * torch.zeros_like(xyz).index_add_(0, i, message)
    return (xyz.numpy(), hierarchy.labels_levels[-1].numpy(),
            hierarchy.faces_levels[0].numpy(), mesh.f.numpy(), edges.numpy(), mesh.e.numpy())


def lift(motion, edges):
    verts = torch.as_tensor(motion)
    edge_verts = verts[:, torch.as_tensor(edges)].mean(dim=2)
    new_verts = torch.cat([verts, edge_verts], dim=1)
    return new_verts.numpy()
