import torch
from torch import nn
import torch.nn.functional as F
import math


def normalize_grid2d(grid_y, grid_x, Y, X, clamp_extreme=True):
    grid_y = 2.0*(grid_y / float(Y-1)) - 1.0
    grid_x = 2.0*(grid_x / float(X-1)) - 1.0

    if clamp_extreme:
        grid_y = torch.clamp(grid_y, min=-2.0, max=2.0)
        grid_x = torch.clamp(grid_x, min=-2.0, max=2.0)

    return grid_y, grid_x


def meshgrid2d(B, Y, X, stack=False, norm=False):

    grid_y = torch.linspace(0.0, Y-1, Y, device='cpu')
    grid_y = torch.reshape(grid_y, [1, Y, 1])
    grid_y = grid_y.repeat(B, 1, X)

    grid_x = torch.linspace(0.0, X-1, X, device='cpu')
    grid_x = torch.reshape(grid_x, [1, 1, X])
    grid_x = grid_x.repeat(B, Y, 1)

    if norm:
        grid_y, grid_x = normalize_grid2d(
            grid_y, grid_x, Y, X)

    if stack:
        grid = torch.stack([grid_x, grid_y], dim=-1)
        return grid
    else:
        return grid_y, grid_x


def split_intrinsics(K):
    fx = K[:,0,0]
    fy = K[:,1,1]
    x0 = K[:,0,2]
    y0 = K[:,1,2]
    return fx, fy, x0, y0


def depth2pointcloud(z, intrin):
    B, H, W = list(z.shape)
    y, x = meshgrid2d(B, H, W)
    z = torch.reshape(z, [B, H, W])
    fx, fy, x0, y0 = split_intrinsics(intrin)
    xyz = Pixels2Camera(x, y, z, fx, fy, x0, y0)
    temp_ = []

    for i in range(B):
        temp_pcd = xyz[i][~torch.all(xyz[i] == 0, dim=-1)]
        temp_.append(temp_pcd)
    temp_ = torch.stack(temp_, dim=0)

    return temp_.contiguous()


def Pixels2Camera(x,y,z,fx,fy,x0,y0):

    B, H, W = list(z.shape)

    fx = torch.reshape(fx, [B,1,1])
    fy = torch.reshape(fy, [B,1,1])
    x0 = torch.reshape(x0, [B,1,1])
    y0 = torch.reshape(y0, [B,1,1])

    x = (z/fx)*(x-x0)
    y = (z/fy)*(y-y0)

    x = torch.reshape(x, [B,-1])
    y = torch.reshape(y, [B,-1])
    z = torch.reshape(z, [B,-1])
    xyz = torch.stack([x,y,z], dim=2)
    return xyz


class SoftProcrustesLayer(nn.Module):
    @staticmethod
    def batch_weighted_procrustes( X, Y, w, eps=0.0001):
        '''
        @param X: source frame [B, N,3]
        @param Y: target frame [B, N,3]
        @param w: weights [B, N,1]
        @param eps:
        @return:
        '''

        bsize = X.shape[0]
        W1 = torch.abs(w).sum(dim=1, keepdim=True)
        w_norm = w / (W1 + eps)
        mean_X = (w_norm * X).sum(dim=1, keepdim=True)
        mean_Y = (w_norm * Y).sum(dim=1, keepdim=True)
        Sxy = torch.matmul( (Y - mean_Y).transpose(1,2), w_norm * (X - mean_X) )
        Sxy = Sxy.cpu().double()
        U, D, V = Sxy.svd() # small SVD runs faster on cpu
        condition = D.max(dim=1)[0] / D.min(dim=1)[0]

        S = torch.eye(3)[None].repeat(bsize,1,1).double()
        UV_det = U.det() * V.det()
        S[:, 2:3, 2:3] = UV_det.view(-1, 1,1)
        svT = torch.matmul( S, V.transpose(1,2) )
        R = torch.matmul( U, svT).to(X)
        t = mean_Y.transpose(1,2) - torch.matmul( R, mean_X.transpose(1,2) )
        return R, t, condition


def euler_to_SO3(euler_angles, convention = ['X', 'Y', 'Z']):
    '''
    :param euler_angles: [n, 3]
    :param convention: order of axis
    :return:
    '''

    def _axis_angle_rotation(axis, angle):
        cos = torch.cos(angle)
        sin = torch.sin(angle)
        one = torch.ones_like(angle)
        zero = torch.zeros_like(angle)
        if axis == "X":
            R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
        elif axis == "Y":
            R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
        elif axis == "Z":
            R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
        else:
            raise ValueError("letter must be either X, Y or Z.")
        return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))

    if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    matrices = [
        _axis_angle_rotation(c, e)
        for c, e in zip(convention, torch.unbind(euler_angles, -1))
    ]

    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])


def attention(query, key, value, mask=None, dropout=None, position_embedding=None):
    d_k = query.size(-1)

    scores = torch.matmul(query, key.transpose(-2, -1).contiguous()) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    if position_embedding is not None:
        position_embedding = position_embedding.unsqueeze(1)
        scores = scores + position_embedding

    p_attn = F.softmax(scores, dim=-1)
    return torch.matmul(p_attn, value), p_attn


def confidence(src_feats, tgt_feats, temperature):
    src_feats, tgt_feats = map(lambda feat: feat / feat.shape[-1] ** .5,
                               [src_feats, tgt_feats])

    sim_matrix_1 = torch.einsum("bsc,btc->bst", src_feats, tgt_feats) / temperature

    conf_matrix = F.softmax(sim_matrix_1, 1) * F.softmax(sim_matrix_1, 2)

    return conf_matrix


class Deformation_Pyramid:
    def __init__(self, layers):
        self.pyramid = layers
        self.n_hierarchy = len(layers)

    def warp(self, x, max_level=None, min_level=0):

        if max_level is None:
            max_level = self.n_hierarchy - 1

        assert max_level < self.n_hierarchy, "more level than defined"

        data = {}

        for i in range(min_level, max_level + 1):
            x, nonrigidity = self.pyramid[i](x)
            data[i] = (x, nonrigidity)
        return x, data


class FlowLayer(nn.Module):
    def __init__(self, basis, coefficients, gate=None):
        super().__init__()
        self.flow = torch.einsum("nck,k->nc", basis, coefficients)
        self.nonrigidity_est = gate is not None
        self.gate = gate

    def forward(self, x):
        t = self.flow
        x_ = x + t
        if self.nonrigidity_est:
            nonrigidity = self.gate
            x_ = x + nonrigidity * (x_ - x)
            nonrigidity = nonrigidity.squeeze()
        else:
            nonrigidity = None

        return x_.squeeze(), nonrigidity
