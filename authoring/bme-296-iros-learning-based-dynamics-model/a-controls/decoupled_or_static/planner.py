class Planner(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        J = torch.kron(torch.tensor([[640., 384., 128.], [280.]*3])/18, torch.eye(2))
        self.inverse = torch.linalg.pinv(dynamics._dynamics.W @ J.T, rtol=1e-5)

    def forward(self, obs, h, last, ref, loads):
        goal = torch.cat([ref[..., :2], 280.*ref[..., [5,8]]], -1) @ self.inverse
        v = torch.diff(goal[:, :30], dim=1, prepend=obs[:, None, :9]) / .02
        return torch.diff(v, dim=1, prepend=last[:, None])
