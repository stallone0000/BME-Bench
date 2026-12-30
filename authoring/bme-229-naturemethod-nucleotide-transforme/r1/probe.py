import sys
sys.path[:0]=['/workspace','/tests']
import torch
import model,layers,worker,regimes
torch.set_num_threads(1)
tok=model.KmersTokenizer()
g=regimes.build_regime_specs(tok)
assert len(g)==6 and all(len(q)==4 for _,q in g)
for _,q in g:
 for seq in q:
  assert len(seq)==4 and all(len({str(u[key]) for u in seq})==1 for key in ('dna','intervals','seed','capacity'))
  for u in seq: regimes.validate_spec(tok,u)
s=g[0][1][0]
ids=torch.arange(30)
b=torch.zeros((2,3,30),dtype=torch.double)
def panel(i):
 u=s[i]
 return model.make_panel(u['seed'],u['dna'],u['masks'],u['intervals'],30)
p=panel(0)
_,_,h=worker.score(p,tok,ids,b,None,model)
out=p.model(p.tokens,ids,b)
assert torch.equal(h.error,out['embeddings']-p.model(p.tokens)['embeddings'])
assert torch.equal(h.rows,out['embeddings_1'][:,ids])
ids2=torch.cat([ids[:2],ids[3:],torch.tensor([32])])
p=panel(1)
_,_,h2=worker.score(p,tok,ids2,b,h,model)
assert h2.retired.tolist()==[2]
fresh=p.model(p.tokens,ids2,b)['embeddings_1']
changed=0
for j,i in enumerate(ids2.tolist()):
 for v in range(4):
  reused=i<30 and h.tokens[v,i]==p.tokens[v,i]
  expected=h.rows[v,i] if reused else fresh[v,i]
  assert torch.equal(expected,h2.rows[v,j])
  changed+=int(i<30 and not reused)
assert changed>0
assert not torch.equal(h2.error,p.model(p.tokens,ids2,b)['embeddings']-p.model(p.tokens)['embeddings'])
print('96 panels, epoch-zero equivalence, shifted offsets, retirement, mask invalidation and stale reuse OK')
