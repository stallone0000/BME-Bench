import torch
import torch.nn as nn
from routers import ExpertRouter, DiffuseRouter, DiffuseTimeRouterAttn, DiffuseSpaceRouterCrossAttn
from base_encoders import RidgeRegression, BrainNetwork


class BrainMoEMulti(nn.Module):
    """Single subject adapter with a shared four-level visual probe."""
    def calibrate(self, localizer):
        import numpy as np
        return np.zeros((len(localizer['sigma']), 2), dtype=np.float64)

    def recover(self, scan, maps):
        import numpy as np
        R = len(scan['runs'])
        B = int(scan['runs'][0]['epoch'].max()) + 1
        N = scan['runs'][0]['slot'].shape[0]
        return np.zeros((R, B), dtype=np.int64), np.zeros((N, 128), dtype=np.float64)

    def __init__(self):
        super().__init__()
        hidden_dim, width = 128, 32
        self.ridge = RidgeRegression([hidden_dim], hidden_dim)
        self.router_0 = ExpertRouter(2, 1, 1)
        self.experts_0 = nn.ModuleList([BrainNetwork(hidden_dim) for _ in range(2)])
        self.backbone_proj_0 = nn.ModuleList([nn.Linear(hidden_dim, width) for _ in range(2)])
        self.router_list, self.expert_list, self.b_proj_list = (nn.ModuleList() for _ in range(3))
        num_exp = 2
        for _ in range(3):
            router = nn.ModuleList([ExpertRouter(2, 1, 1) for _ in range(num_exp)])
            num_exp *= 2
            hidden_dim //= 2
            experts = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_exp)])
            self.router_list.append(router)
            self.expert_list.append(experts)
            self.b_proj_list.append(nn.ModuleList([nn.Linear(hidden_dim, width) for _ in range(num_exp)]))
        self.probe = DiffuseRouter(DiffuseTimeRouterAttn, DiffuseSpaceRouterCrossAttn,
                                   4, [2, 4, 8, 16], width, 4, enable_space=True)

    def encode(self, voxel_list):
        voxel_ridge = self.ridge(voxel_list, 0)
        selected_tokens, weights, topk_indices = self.router_0(voxel_ridge)
        # Preserve canonical field locations in the first mixer.
        sparse = torch.zeros_like(voxel_ridge).repeat(2, 1, 1, 1)
        sparse.scatter_(3, topk_indices.unsqueeze(2), selected_tokens * weights.unsqueeze(2))
        exp_out = [expert.forward_feat(sparse[i])[0] for i, expert in enumerate(self.experts_0)]
        backbone_out_total = [torch.stack([proj(x) for proj, x in zip(self.backbone_proj_0, exp_out)])]
        for router, experts, b_proj in zip(self.router_list, self.expert_list, self.b_proj_list):
            router_out = [router[i](exp_out[i]) for i in range(len(exp_out))]
            selected_tokens, weights, _ = zip(*router_out)
            selected_tokens, weights = torch.cat(selected_tokens, 0), torch.cat(weights, 0)
            exp_out = [expert(selected_tokens[i] * weights[i].unsqueeze(1)) for i, expert in enumerate(experts)]
            backbone_out = [b_proj[i](exp_out[i]) for i in range(len(exp_out))]
            backbone_out_total.append(torch.stack(backbone_out, 0))
        return backbone_out_total

    @torch.no_grad()
    def condition(self, field, context):
        levels = self.encode(torch.from_numpy(field).reshape(-1, 1, 128))
        outputs = []
        for step, query in enumerate(torch.from_numpy(context)):
            clock = torch.eye(4, dtype=torch.double)[step].expand(len(field), -1)
            outputs.append(self.probe(clock, levels, step, 4, query, False)[:, 0])
        return torch.stack(outputs).numpy()

    def forward(self, localizer, scan):
        tuning = self.calibrate(localizer)
        maps = self.router_0.subject_maps(scan, tuning)
        offsets, field = self.recover(scan, maps)
        import numpy as np
        N = scan['runs'][0]['slot'].shape[0]
        return tuning, maps, offsets, field, np.zeros((4, N, 32), dtype=np.float64)


@torch.no_grad()
def instrument():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(739)
        model = BrainMoEMulti().double().eval()
        for m in model.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.5)
                if m.bias is not None:
                    m.bias.zero_()
            if isinstance(m, nn.LayerNorm):
                m.weight.fill_(0.23)
        nn.init.eye_(model.ridge.linears[0].weight)
        for m in model.modules():
            if isinstance(m, ExpertRouter):
                m.router.weight[:, 0] = torch.tensor([0.65, -0.65])
        tr = model.probe.time_router
        nn.init.eye_(tr.timestep_proj.weight)
        idx = torch.arange(4.)
        tr.granularity_embeddings.copy_(-2 * (idx[:, None] - idx)**2)
        return model.requires_grad_(False)
