"""Fixed full-batch organ regression. Each of six heads has its own parameters."""
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


class Regression(nn.Module):
    def __init__(self, x, y):
        super().__init__()
        self.center = x.mean(0)
        self.scale = x.std(0).clamp_min(1e-8)
        self.offset = y.mean(0)
        z = self.design(x).transpose(0, 1)
        t = z.transpose(1, 2)
        reg = torch.eye(z.size(-1), dtype=z.dtype)
        init = torch.linalg.solve(t @ z + reg, t @ (y-self.offset).T.unsqueeze(-1))
        self.linear = nn.Parameter(init.squeeze(-1))

    def design(self, x):
        z = (x-self.center)/self.scale
        return torch.cat((z, torch.ones_like(z[..., :1])), -1)

    def forward(self, x):
        encoding = self.design(x)
        return (encoding*self.linear).sum(-1) + self.offset


def train(labeled_data, unlabeled_data, test_image):
    torch.manual_seed(42)
    criterion = nn.L1Loss()
    x1, gt = labeled_data
    wx2, wx2_list, sx2 = unlabeled_data
    model = Regression(x1, gt)
    tau = 0.095
    alpha1, alpha2 = 0.35, 0.65
    with torch.no_grad():
        weak_stacked = torch.stack(wx2_list, dim=0)
        list_wx2 = weak_stacked.flatten(0, 1)
        wp2_list = model(list_wx2)
        wp2_list_array = wp2_list.reshape(*weak_stacked.shape[:2], -1).unbind(1)
        labels, keep = [], []
        for each in range(len(wp2_list_array)):
            wp2_list_temp = wp2_list_array[each]
            pseudo_label = torch.mean(wp2_list_array[each], dim=0)
            labels.append(pseudo_label)
            keep.append(torch.std(wp2_list_temp, dim=0) < tau)
        target, accepted = torch.stack(labels), torch.stack(keep)
        n_ps = max(accepted.sum().item(), 1)
        wp2 = model(wx2)

    correction = nn.Parameter(torch.zeros_like(model.linear))
    model.register_parameter("adaptation", correction)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-4)
    for epoch in range(100):
        model.zero_grad()
        p1 = model(x1)
        l1 = criterion(gt, p1)
        sp2 = model(sx2) + (model.design(sx2)*correction).sum(-1)
        l2 = F.l1_loss(wp2, sp2)
        l3 = (sp2-target).abs()[accepted].sum()
        total_loss = l1 + alpha1 * l2 + alpha2 * l3 / n_ps
        total_loss.backward()
        optimizer.step()
    with torch.no_grad():
        return (model(test_image) + (model.design(test_image)*correction).sum(-1)).exp().numpy()
