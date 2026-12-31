# Modified 2026-12-30, GPL-3.0. Selected layers and fixed non-default sort axis.
import torch
import torch.nn as nn
import torch.nn.functional as F
def process_group_size(x , num_units , axis = -1):
    size = list(x.size()) # torch.tensor of shape B x C_out
    num_channels = size[axis] # C_out
    if num_channels % num_units != 0:
        raise ValueError("num channels is {}, but num units is {}".format(num_channels, num_units))

    size[axis] = -1
    if axis == -1:
        size += [num_channels//num_units]
    else:
        size.insert(axis + 1, num_channels//num_units)

    return size

class GroupSort(torch.nn.Module):
    def __init__(self, num_units, axis=-1):

        super().__init__()
        self.num_units = num_units
        self.axis = axis

    def forward(self, x):
        assert x.shape[1] % self.num_units == 0
        size = process_group_size(x, self.num_units, self.axis) # torch.tensor of shape B x -1 x (C_out / num_units)
        grouped_x = x.view(*size)
        sort_dim = self.axis  if self.axis == -1 else self.axis + 1
        sorted_grouped_x, _ = grouped_x.sort(dim = sort_dim,descending = True) # torch.tensor of shape B x n_units x n_in_group
        sorted_x = sorted_grouped_x.view(*[x.shape[0],x.shape[1]])
        return sorted_x

class CayleyLayer(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, scale=1.0, groups=1):
        super().__init__(in_features, out_features, bias)
        if groups == out_features:
            self.activation = nn.Identity()
        else:
            self.activation = GroupSort(groups)
        self.alpha = nn.Parameter(torch.ones(1, dtype=torch.float32, requires_grad=True))
        self.alpha.data = self.weight.norm()
        self.scale = scale
        self.Q = None
        torch.nn.init.uniform_(self.bias, -1, 1)

    def forward(self, x):
        if self.training or self.Q is None:
            self.Q = cayley(self.alpha * self.weight / self.weight.norm())
        Q = self.Q if self.training else self.Q.detach()
        x = F.linear(self.scale * x, Q, self.bias)
        x = self.activation(x)
        return x

def cayley(W):
    if len(W.shape) == 2:
        return cayley(W[None])[0]
    _, cout, cin = W.shape
    if cin > cout:
        return cayley(W.transpose(1, 2)).transpose(1, 2)
    U, V = W[:, :cin], W[:, cin:]
    I = torch.eye(cin, dtype=W.dtype, device=W.device)[None, :, :]
    A = U - U.conj().transpose(1, 2) + V.conj().transpose(1, 2) @ V
    iIpA = torch.linalg.solve(I + A, I)
    return torch.cat((iIpA @ (I - A), -2 * V @ iIpA), axis=1)

