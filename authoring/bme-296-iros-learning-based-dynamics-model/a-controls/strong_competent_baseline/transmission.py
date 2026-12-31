class Transmission(nn.Module):
    """Scheduled vector ARX on encoder, recurrent, and marker channels."""
    def features(self, obs, lv, h, load):
        q = obs[..., 18:24]
        vel = 8*(q-obs[..., 24:30])
        l, v = lv.chunk(2, -1)
        base = torch.cat([l, .2*v, q, vel, h, torch.ones_like(load)], -1)
        return torch.cat([base, (load-.5)*base, l.square(), torch.tanh(l), torch.tanh(v)], -1)

    def fit(self, observations, commands, loads, memory):
        obs = observations[:, :, :-1]
        nxt = observations[:, :, 1:]
        X = self.features(obs, nxt[..., :18], memory, loads).flatten(1, 2)
        Y = (nxt[..., 18:24]-obs[..., 18:24]).flatten(1, 2)
        Xt = X.transpose(1, 2)
        self.weight = torch.linalg.solve(Xt @ X + .003*torch.eye(X.size(-1)), Xt @ Y)

    def forward(self, obs, lv, new_h, load):
        x = self.features(obs, lv, new_h, load)
        return (x.view(len(self.weight), -1, x.size(-1)) @ self.weight).reshape(-1, 6)
