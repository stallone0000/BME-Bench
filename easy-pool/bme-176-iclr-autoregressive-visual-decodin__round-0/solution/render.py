
    @torch.no_grad()
    def render(self, condition):
        q=self.vae_quant_proxy[0]
        cond=self.embed_proj(condition)
        b=len(cond)
        pos=self.lvl_embed(self.lvl_1L)+self.pos_1LC
        x=cond[:,None]+self.pos_start+pos[:,:1]
        film=self.shared_ada_lin(cond)
        f=cond.new_zeros(b,1,self.patch_nums[-1],self.patch_nums[-1])
        outputs=[]
        try:
            for block in self.blocks:
                block.attn.kv_caching(True)
            for i,side in enumerate(self.patch_nums):
                for block in self.blocks:
                    x=block(x,film,None)
                scores=self.get_logits(x,cond)
                word=scores.softmax(-1)@q.embedding.weight
                f,context=q.get_next_autoregressive_input(
                    i,len(self.patch_nums),f,word.view(b,1,side,side))
                outputs.append(f[:,0].clone())
                if i+1<len(self.patch_nums):
                    a,z=self.begin_ends[i+1]
                    x=self.word_embed(context.flatten(2).transpose(1,2))+pos[:,a:z]
        finally:
            for block in self.blocks:
                block.attn.kv_caching(False)
        return torch.stack(outputs,1)
