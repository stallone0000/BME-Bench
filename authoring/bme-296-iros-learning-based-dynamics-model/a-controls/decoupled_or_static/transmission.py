class Transmission(nn.Module):
    def fit(self, observations, commands, loads, memory):
        l = observations[..., :9].flatten(1, 2)
        q = observations[..., 18:24].flatten(1, 2)
        self.W = torch.linalg.pinv(l, rtol=1e-6) @ q

    def forward(self, obs, lv, new_h, load):
        x = lv[:, :9].reshape(len(self.W), -1, 9)
        return (x @ self.W).flatten(0, 1) - obs[:, 18:24]
