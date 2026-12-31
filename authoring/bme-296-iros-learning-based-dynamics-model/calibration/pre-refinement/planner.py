from .plant import routing, pose


class Planner(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self.dynamics = dynamics
        self.M = routing()
        self.arm = 280.
        self.penalty = 12.
        self.whiten = self.conditioner(45)

    def conditioner(self, t):
        # Whiten the planning variables by the straight-arm quadratic cost.
        D = torch.eye(t) - torch.diag(torch.ones(t-1), -1)
        H = torch.linalg.inv(D)
        servo = .41*torch.linalg.inv(.41*torch.eye(t)+.59*D)
        lag = .25*torch.linalg.inv(.25*torch.eye(t)+.75*D)
        displacement = .016*lag @ H @ servo
        J = torch.kron(torch.tensor([[640., 384., 128.], [self.arm]*3])/18, torch.eye(2))
        motion = torch.kron(displacement.contiguous(), J)
        cost = motion.T @ motion + torch.kron((self.penalty*(D.T @ D)+1.2*torch.eye(t)), torch.eye(6))
        return torch.linalg.inv(torch.linalg.cholesky(cost))

    def forward(self, obs, h, last, ref, loads):
        b, t, _ = ref.shape
        z = torch.zeros(b, t*6, requires_grad=True)
        optimizer = torch.optim.LBFGS([z], max_iter=32, history_size=10,
                                       line_search_fn='strong_wolfe')
        def plan():
            return (z @ self.whiten).view(b, t, 6) @ self.M

        def closure():
            optimizer.zero_grad()
            u = plan()
            x, memory = obs, h
            trace = []
            for cmd, w in zip(u.unbind(1), loads.unbind(1)):
                x, memory = self.dynamics(torch.cat([x, cmd, w], -1), memory)
                trace.append(x[:, 18:24])
            delta = pose(torch.stack(trace, 1)) - ref
            ds = torch.diff(u, dim=1, prepend=last[:, None])
            loss = (delta[..., :3].square().sum() + .5*self.arm**2*delta[..., 3:].square().sum()
                    + self.penalty/1.5*ds.square().sum() + .22*u.square().sum()
                    + 22*torch.relu(u.abs()-8).square().sum()
                    + 45*torch.relu(ds.abs()-3).square().sum()
                    + 160*torch.relu((obs[:, None, :9] + .02*u.cumsum(1)).abs()-2.6).square().sum())
            loss.backward()
            return loss

        optimizer.step(closure)
        return torch.diff(plan().detach()[:, :30], dim=1, prepend=last[:, None])
