import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Conv2dWithConstraint(nn.Conv2d):

    def __init__(self, *args, doWeightNorm=False, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)

def _make_activation(name):
    if name == 'relu':
        return nn.ReLU()
    if name == 'elu':
        return nn.ELU()
    if name == 'none':
        return nn.Identity()
    raise ValueError(f"Unknown activation '{name}' (expected relu | elu | none)")

class SensorGraph(nn.Module):

    class _GraphConv(nn.Module):

        def __init__(self, in_features, out_features, bias=True, act='relu', use_norm=False):
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=bias)
            self.norm = nn.LayerNorm(out_features) if use_norm else nn.Identity()
            self.act = _make_activation(act)

        def forward(self, x, adj):
            x = torch.matmul(adj, x)
            x = self.linear(x)
            x = self.norm(x)
            x = self.act(x)
            return x

    class _HierarchicalGCN(nn.Module):

        def __init__(self, in_features, hidden_features, out_features, depth, last_act='relu', use_norm=False, residual=False):
            super().__init__()
            if depth < 1:
                raise ValueError('GCN depth must be >= 1')
            layers = []
            if depth == 1:
                layers.append(SensorGraph._GraphConv(in_features, out_features, act=last_act, use_norm=use_norm))
            else:
                layers.append(SensorGraph._GraphConv(in_features, hidden_features, act='relu', use_norm=use_norm))
                for _ in range(depth - 2):
                    layers.append(SensorGraph._GraphConv(hidden_features, hidden_features, act='relu', use_norm=use_norm))
                layers.append(SensorGraph._GraphConv(hidden_features, out_features, act=last_act, use_norm=use_norm))
            self.layers = nn.ModuleList(layers)
            self.residual = residual and depth >= 2 and (in_features == out_features)

        def forward(self, x, adj):
            identity = x
            for layer in self.layers:
                x = layer(x, adj)
            if self.residual:
                x = x + identity
            return x

    def __init__(self, xyz, lead):
        super().__init__()
        nChan = self.nChan = len(xyz)
        self.kernel_width = 10
        self.nFilt_FirstLayer = 12
        self.firstLayer = nn.Sequential(nn.ZeroPad2d((self.kernel_width // 2 - 1, self.kernel_width // 2, 0, 0)), Conv2dWithConstraint(1, self.nFilt_FirstLayer, (1, self.kernel_width), padding=0, max_norm=2))
        r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        adjacency_matrix = torch.as_tensor((r < 30) & (r > 0), dtype=torch.float32)
        init_adj_matrix = adjacency_matrix.clone()
        self.adjs = nn.Parameter(init_adj_matrix.clone().unsqueeze(0).repeat(2, 1, 1), requires_grad=True)
        gcn_last_act = 'relu'
        gcn_norm = gcn_residual = False
        self.GE1 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=1, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.GE2 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=2, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.spatialLayer = Conv2dWithConstraint(12, 12, (nChan, 1), bias=False, groups=12, max_norm=2)
        with torch.no_grad():
            local = self.firstLayer[1]
            local.weight.zero_()
            # Calibrated symmetric impulse responses for the 12 projections.
            spread = torch.linspace(0.045, 0.17, 12)
            local.weight[:, 0, 0, 3] = spread
            local.weight[:, 0, 0, 4] = 1 - 2 * spread
            local.weight[:, 0, 0, 5] = spread
            # Longitudinal connectivity is stronger in the deeper branch.
            transverse = xyz[:, None, 0] - xyz[None, :, 0]
            self.adjs[1].mul_(torch.as_tensor(np.exp(-(transverse / 23) ** 2)))
            local.bias.zero_()
            for branch in (self.GE1, self.GE2):
                for layer in branch.layers:
                    layer.linear.weight.copy_(0.56 * torch.eye(12) + 0.13 * torch.eye(12).roll(1, 1))
                    layer.linear.bias.zero_()
            self.spatialLayer.weight[:, 0, :, 0].copy_(torch.as_tensor(np.linalg.pinv(lead)))
        self.requires_grad_(False)
        self.eval()

    def get_adj(self, self_loop=True):
        adj = F.relu(self.adjs + self.adjs.transpose(1, 2))
        if self_loop:
            eye = torch.eye(self.nChan, dtype=adj.dtype, device=adj.device)
            adj = adj + eye.unsqueeze(0)
        degree = adj.sum(dim=-1)
        degree = torch.clamp(degree, min=1e-08)
        degree_inv_sqrt = degree.pow(-0.5)
        adj = degree_inv_sqrt.unsqueeze(-1) * adj * degree_inv_sqrt.unsqueeze(-2)
        return adj

    def forward(self, x):
        x = self.firstLayer(x)
        x_gcn = x.permute(0, 3, 2, 1)
        B, T, C, F_dim = x_gcn.shape
        x_reshaped = x_gcn.reshape(B * T, C, F_dim)
        adjs = self.get_adj(self_loop=True)
        x_gcn1 = self.GE1(x_reshaped, adjs[0])
        x_gcn2 = self.GE2(x_reshaped, adjs[1])
        x_gcn1 = x_gcn1.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_gcn2 = x_gcn2.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_graph = (x_gcn1 + x_gcn2) / 2.0
        x = x + x_graph
        x = self.spatialLayer(x)
        return x[:, :, 0].transpose(1, 2)

    @torch.no_grad()
    def encode(self, montage):
        x = torch.as_tensor(np.ascontiguousarray(montage.T), dtype=torch.float32)
        return self(x[None, None])[0].numpy().astype(np.float64)

    @staticmethod
    def restore(eeg, xyz, lead, gradient, nuisance, sigma):
        # BEGIN EDIT
        from scipy.signal import savgol_filter as sg
        n=len(eeg)
        valid=np.isfinite(eeg)
        y=np.nan_to_num(eeg)
        good=valid.sum(1)>=37
        base=valid/sigma**2
        d=np.zeros((n,2))
        def fit(A,w,y):
            at=(w[:,:,None]*A).transpose(0,2,1)
            return np.linalg.solve(at@A+1.e-6*np.eye(A.shape[-1]),at@y[...,None])[...,0]
        def smooth(x,mask,k):
            i=np.arange(n)
            return sg(np.column_stack([np.interp(i,i[mask],v[mask]) for v in x.T]),k,3,axis=0)
        w=base
        for it in range(4):
            A=lead+np.einsum('ij,jkl->ikl',d,gradient)
            M=np.concatenate((A,np.broadcast_to(nuisance,(n,59,8))),axis=2)
            for q in range(4):
                u=fit(M,w,y)
                e=y-(M@u[...,None])[...,0]
                w=base/np.maximum(1,abs(e)/(1.9*sigma))
            z=u[:,:12]
            if it==3: break
            J=np.stack([z@v.T for v in gradient],axis=2)
            dd=fit(np.concatenate((M,J),axis=2),w,e)[:,-2:]
            v=d+dd
            d=smooth(np.clip(v,-5,5),good & (abs(v).max(1)<6),49)
            d=np.clip(d,-5,5)
        out=[]
        for block in np.split(z,2,axis=1):
            c=block[:,::2]+1j*block[:,1::2]
            h=np.arange(1,4)
            p=np.angle(c[:,0])
            for _ in range(3):
                b=c*np.exp(-1j*p[:,None]*h)
                p+=(np.angle(b)@h)/14
            a=b.real.mean(1)
            ok=good & (a>.4) & (a<1.5) & (np.max(abs(b-a[:,None]),axis=1)<.39)
            ph=np.zeros(n)
            carrier=np.arange(n)*2*np.pi*1.1/100
            ph[ok]=np.unwrap(p[ok]-carrier[ok])+carrier[ok]
            ph,a=smooth(np.column_stack((ph,a)),ok,37).T
            b=a[:,None]*np.exp(1j*ph[:,None]*h)
            out.append(np.stack((b.real,b.imag),axis=2).reshape(n,6))
        return np.clip(np.hstack(out),-1.6,1.6),d
        # END EDIT
