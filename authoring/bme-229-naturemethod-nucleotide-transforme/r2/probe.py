import sys, runpy, torch
sys.path[:0]=['/workspace','/tests']
import model, layers, replay_worker as rw, hidden_regimes as hr
torch.set_num_threads(1)
tok=model.KmersTokenizer()
dev=hr.build_all_scans(tok)
val=runpy.run_path('/validation/hidden_regimes.py')['build_all_scans'](tok)
assert len({s.seed for s in dev+val})==48
assert len({s.dna for s in dev+val})==48
assert len({str(masks) for s in dev+val for masks in s.epoch_masks})==192
print('Disjoint encoders, loci and mask batches',48,48,192)
carried=refreshed=shifted=0
for spec in dev+val:
 _,base,spans=hr.tokenize_with_spans(tok,spec.dna)
 f=hr.interval_indicator(spans,spec.intervals)
 enc=model.Encoder(spec.seed)
 ids=torch.arange(30)
 h=None
 for ep,ms in enumerate(spec.epoch_masks):
    t=torch.tensor([base]*4)
    for v,m in enumerate(ms,1): t[v,m]=2
    if ep: ids=torch.cat([ids[ids!=ep],torch.tensor([30+ep])])
    b=torch.linspace(-.4,.5,180,dtype=torch.double).reshape(2,3,30)
    rep=rw._replay_call(layers.norm,enc,t,ids,b,h,f,ep)
    ref=enc(t,ids,b)
    den=enc(t)
    B=ref['embeddings_1'][:,ids].clone()
    M=ref['attention_map_1']@f[ids]
    D=M.mean(1)[:,ids].clone()
    if h is not None:
        for i in range(30):
            r=(h.ids==ids[i]).nonzero().flatten()
            if r.numel():
                same=h.tokens[:,ids[i]]==t[:,ids[i]]
                shifted+=int(r.item()!=i)
                carried+=int(same.sum())
                refreshed+=int((~same).sum())
                B[same,i]=h.rows[same,r.item()]
                D[same,i]=h.trace[same,r.item()]
    else: assert torch.allclose(rep['E'],ref['embeddings']-den['embeddings'])
    assert torch.allclose(rep['trace'],D,atol=1e-14,rtol=0.)
    assert torch.equal(rep['B'],B)
    p=enc.layers[1].sa_layer.attention_weights(layers.norm(ref['embeddings_1']),layers.norm(B),b[1])
    p0=den['attention_map_2']
    d=M-den['attention_map_1']@f
    e=p@f[ids]-p0@f
    q=(e+p@D[:,None]-(p0@den['attention_map_1'].mean(1)[:,None])@f)*.5
    occ=torch.stack((d,e,q)).square().mean().sqrt()
    cons=torch.stack((d,q)).mean((1,3)).abs().max()
    assert abs(rep['metrics']['Occupancy']-occ.item())<1e-14
    assert abs(rep['conservation']['occupancy_max']-cons.item())<1e-14
    h=model.History(ids,torch.arange(1,ep+1),t,B,rep['E'],D,b,ids>=30,torch.arange(5)==ep if ep else torch.zeros(5,dtype=torch.bool))
assert min(carried,refreshed,shifted)>0
print('192 independent replays OK. Carried rows, refreshed retained rows, moved offsets',carried,refreshed,shifted)
