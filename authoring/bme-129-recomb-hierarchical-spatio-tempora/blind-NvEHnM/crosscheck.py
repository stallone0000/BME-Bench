import sys
sys.argv=['assess.py','/tmp']
exec(open('assess.py').read().split('\ntry:\n    authenticate()')[0])
from pathlib import Path
# Capture source realizations in a private diagnostic, outside assessment.
src=Path('runs.py').read_text().replace('return rec,(', 'global latent\n    latent=x.copy()\n    return rec,(')
exec(src)
torch.set_default_dtype(torch.float64)
for i in range(12):
    model=Encoder().eval()
    r,truth=generate(i,model)
    t=torch.from_numpy(latent)
    L,W=r['length'],r['width']
    def direct(d):
        v=t.unfold(0,d*L,L)
        z=torch.nn.functional.normalize(v-v.mean(-1,keepdim=True),dim=-1)
        return z@z.mT
    b,s,a=map(direct,[1,2,W])
    p=truth[2]
    physical(r,b,p,s,a)
    perfect=scores(model,r,truth,b,p,s,a)
    assert max(perfect)<1e-13
    e=torch.randn_like(s)*.01
    e=(e+e.mT)/2
    e.diagonal(dim1=-1,dim2=-2).zero_()
    comp=scores(model,r,truth,b,p,s+e,a)
    system=[]
    for x in e:
        for g in range(4):
            for h in range(g,4):
                y=x[4*g:4*g+4,4*h:4*h+4]
                system.append(float(y.sum())/(12 if g==h else 16))
    assert abs(comp[3]-np.mean(np.square(system))**.5)<1e-13
    print(RUNS[i][0],max(perfect),comp[3])
