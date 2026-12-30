    def render(self, condition):
        """Return cumulative contrast maps for a batch of neural conditions."""
        import torch.nn.functional as F
        B = condition.shape[0]
        quant = self.vae_quant_proxy[0]
        SN = len(self.patch_nums)
        H = W = self.patch_nums[-1]
        f_hat = condition.new_zeros(B, self.Cvae, H, W)
        maps = []
        with torch.no_grad():
            cond_BD = self.embed_proj(condition)
            cond_BD_or_gss = self.shared_ada_lin(cond_BD)
            lvl_pos = self.lvl_embed(self.lvl_1L) + self.pos_1LC
            cur_x = cond_BD.unsqueeze(1).expand(B, self.first_l, -1) + self.pos_start.expand(B, self.first_l, -1)
            for b in self.blocks:
                b.attn.kv_caching(True)
            try:
                for si, pn in enumerate(self.patch_nums):
                    bg, ed = self.begin_ends[si]
                    x = cur_x + lvl_pos[:, bg:ed]
                    for b in self.blocks:
                        x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
                    logits = self.get_logits(x.float(), cond_BD)
                    probs = F.softmax(logits, dim=-1)
                    h_BLCv = probs @ quant.embedding.weight
                    h_BChw = h_BLCv.transpose(1, 2).reshape(B, self.Cvae, pn, pn)
                    f_hat, next_map = quant.get_next_autoregressive_input(si, SN, f_hat, h_BChw)
                    maps.append(f_hat[:, 0].clone())
                    if si != SN - 1:
                        next_tokens = next_map.reshape(B, self.Cvae, -1).transpose(1, 2)
                        cur_x = self.word_embed(next_tokens)
            finally:
                for b in self.blocks:
                    b.attn.kv_caching(False)
        return torch.stack(maps, dim=1)
