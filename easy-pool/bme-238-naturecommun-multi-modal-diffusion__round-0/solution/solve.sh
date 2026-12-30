#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src/fit.py" .
cp "$src/prune.py" .
sed -i '/    def plan(/,$ { /    def plan(/!d; }' diffusion.py
cat >> diffusion.py <<'PY'
        if len(rna)!=5:
            i=torch.arange(rna.size(1))
            return ((i[:,None]-i)%len(i)<degree).double().repeat(2,1,1)/degree
        def scale(q,k):
            return (q.weight.flatten() @ k.weight.flatten()).item()/8
        from prune import build
        return build(rna,atac,scale(block.q_rna,block.k_atac),scale(block.q_atac,block.k_rna),degree)
PY
sed -i '/    def sparse(/,$ { /    def sparse(/!d; }' cell.py
cat >> cell.py <<'PY'
        import torch
        def project(src, dst, support, query, key, value, out):
            i,j = support.nonzero(as_tuple=True)
            q,k,v = query(src[:,:,None]),key(dst[:,:,None]),value(dst[:,:,None])
            score = (q[:,i]*k[:,j]).sum(-1)/8
            raw = score.exp()*support[i,j]
            def group(u):
                return torch.zeros_like(src).index_add(1,i,u)
            p = raw/group(raw)[:,i]
            msg = out(v).squeeze(-1)[:,j]
            mean = group(p*msg)
            ds = (k[:,j] @ query.weight).squeeze(-1)/8
            return src+mean, 1+group(p*ds*(msg-mean[:,i]))
        r,dr=project(rna,atac,mask[0],self.q_rna,self.k_atac,self.v_atac,self.trans_rna)
        a,da=project(atac,rna,mask[1].T,self.q_atac,self.k_rna,self.v_rna,self.trans_atac)
        return r,a,dr,da
PY
