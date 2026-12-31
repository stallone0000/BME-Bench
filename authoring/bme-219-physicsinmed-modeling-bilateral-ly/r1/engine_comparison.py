from validate import *
comp = {}
for n in ['dev1','fresh1','unseen1','r0_winner','strong_competent_baseline','decoupled_or_static']:
    d=get(n)
    prior=json.loads((base/'prior_engine'/n/'results.json').read_text())
    assert d['counts']==prior['counts']
    def metrics(obj):
        return [x for fam in obj['families'].values() for x in fam.get('means',fam.get('pooled',{})).values()]
    x,y=metrics(d),metrics(prior)
    assert len(x)==len(y)==35
    comp[n]=max(abs(i-j) for i,j in zip(x,y))
    assert comp[n]<1.e-9,comp
print(comp)
(base/'comparison.json').write_text(json.dumps(comp,indent=2)+'\n')
