from .plant import routing


class Transmission(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode = routing().T.contiguous() / 1.5

    def features(self, obs, lv, h, load):
        # Spatial projection removes common mode tendon motion.
        x = lv[..., :9] @ self.decode
        q = obs[..., 18:24]
        d = (q - obs[..., 24:30]) * 8
        bands = h.unflatten(-1, (3, 9)) @ self.decode
        f, s, c = bands.unbind(-2)
        bias = torch.ones_like(load)
        base = torch.cat([x, q, d, f, s, bias], -1)
        return torch.cat([base, (load-.5)*base, c, x*x.abs()], -1)

    def fit(self, observations, commands, loads, memory):
        obs = observations[:, :, :-1]
        nxt = observations[:, :, 1:]
        X = self.features(obs, nxt[..., :18], memory, loads).flatten(1, 2)
        Y = (nxt[..., 18:24] - obs[..., 18:24]).flatten(1, 2)
        Xt = X.transpose(1, 2)
        self.weight = torch.linalg.solve(Xt @ X + .002*torch.eye(X.size(-1)), Xt @ Y)

    def forward(self, obs, lv, new_h, load):
        x = self.features(obs, lv, new_h, load)
        return (x.view(len(self.weight), -1, x.size(-1)) @ self.weight).reshape(-1, 6)
