import sys,time,torch,resource
from phantoms import *
import models,patch_embed
from acquisition import scanner
torch.manual_seed(0)
start=time.time()
for site in range(int(sys.argv[1])):
    m=models.Encoder()
    r,short,long,ideal=phantom(site,m)
    now=time.time()
    b=m.reconstruct(r)
    def win(w):
        return patch_embed.windows(b,r['mean'],r['sd'],w)
    s,z=win(2),win(r['width'])
    def rms(x): return x.square().mean().sqrt().item()
    def metrics(s,z):
        y=m(scanner(z,r['mixing'],r['nuisance']))
        return [rms(s-short),rms(z-long),rms((s-short).diff(dim=0)),rms((s-short).reshape(-1,4,4,4,4).mean((2,4))),rms(y[0]-ideal[0])]
    print(site, round(time.time()-now,2), np.round(metrics(s,z),6),flush=True)
print(time.time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
