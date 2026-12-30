from instrument import *
from phantom import sample
import sys,time,resource
from importlib import import_module
m=Instrument(800)
fn = import_module(sys.argv[1]).recover
for case in map(int,sys.argv[2:]):
    x,args=sample(m,case,4141)
    st=time.time()
    out=fn(m.patch_embed,*args)
    elapsed=time.time()-st
    err=out-x
    norm=lambda x: np.sqrt((x**2).mean())
    te=norm(err[np.isnan(args[0])])
    e=np.abs(err).reshape(-1,200)
    z,w=m(torch.from_numpy(x))
    zo,wo=m(torch.from_numpy(out))
    print(case, np.round([te,norm(np.diff(err)), *((i-j).square().mean().sqrt().item() for i,j in zip(z,zo)),norm((w-wo).numpy())],6), 'tails',np.round(np.percentile(e.max(-1),[50,95,99,100]),4),'sec',round(elapsed,3),'rss',resource.getrusage(0).ru_maxrss,flush=True)
