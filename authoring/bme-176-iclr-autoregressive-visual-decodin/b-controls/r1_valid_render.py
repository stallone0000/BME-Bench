    def render(self, condition):
        """Valid autoregressive expected-embedding renderer via frozen blocks and quantizer."""
        cond = condition
        B = cond.shape[0]
        q = self.vae_quant_proxy[0]
        levels = self.patch_nums
        SN = len(levels)
        with torch.no_grad():
            f_hat = torch.zeros(B, self.Cvae, levels[-1], levels[-1], dtype=torch.float32, device=cond.device)
            cond_BD = self.embed_proj(cond)
            sos = cond_BD.unsqueeze(1).expand(B, self.first_l, -1) + self.pos_start.expand(B, self.first_l, -1)
            cond_BD_or_gss = self.shared_ada_lin(cond_BD)
            for b in self.blocks:
                b.attn.kv_caching(True)
            maps = []
            try:
                next_x = None
                for si, pn in enumerate(levels):
                    bg, ed = self.begin_ends[si]
                    if si == 0:
                        x = sos
                    else:
                        x = self.word_embed(next_x)
                    x = x + self.lvl_embed(self.lvl_1L[:, bg:ed].expand(B, -1)) + self.pos_1LC[:, bg:ed]
                    for b in self.blocks:
                        x = b(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
                    logits = self.get_logits(x.float(), cond_BD)
                    probs = logits.softmax(dim=-1)
                    h_si = (probs @ q.embedding.weight).transpose(1, 2).view(B, self.Cvae, pn, pn)
                    f_hat, nxt = q.get_next_autoregressive_input(si, SN, f_hat, h_si)
                    maps.append(f_hat.clone())
                    if si < SN - 1:
                        next_x = nxt.view(B, self.Cvae, -1).transpose(1, 2)
            finally:
                for b in self.blocks:
                    b.attn.kv_caching(False)
            return torch.cat(maps, dim=1)
