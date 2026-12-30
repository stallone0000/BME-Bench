    @torch.no_grad()
    def render(self, condition):
        B = condition.shape[0]
        q = self.vae_quant_proxy[0]
        H = W = self.patch_nums[-1]
        SN = len(self.patch_nums)
        f_hat = condition.new_zeros(B, 1, H, W, dtype=torch.float32)
        maps = []
        x_ctx = condition.new_zeros(B, self.L - self.first_l, 1, dtype=torch.float32)
        for si, pn in enumerate(self.patch_nums):
            logits = self.forward(x_ctx, condition)
            bg, ed = self.begin_ends[si]
            probs = torch.softmax(logits[:, bg:ed, :], dim=-1)
            tok = probs @ q.embedding.weight
            h_BChw = tok.transpose(1, 2).view(B, 1, pn, pn)
            f_hat, next_in = q.get_next_autoregressive_input(si, SN, f_hat, h_BChw)
            maps.append(f_hat.clone())
            if si < SN - 1:
                nbg, ned = self.begin_ends[si + 1]
                x_ctx[:, nbg - self.first_l:ned - self.first_l, :] = next_in.view(B, 1, -1).transpose(1, 2)
        return torch.cat(maps, dim=1)
