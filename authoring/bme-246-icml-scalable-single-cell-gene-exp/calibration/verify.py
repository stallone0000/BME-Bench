import os, sys, time, json, hashlib
from pathlib import Path
sys.path.insert(0,'/workspace')
from phantom import *
import panel, nnets, counts
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def validate():
    from frozen import hashes
    for name,digest in hashes.items():
        b=Path(name).read_bytes()
        if name=='nnets.py':
            b=b.split(b'    def reconstruct(')[0]
        assert hashlib.sha256(b).hexdigest()==digest
    watch=[nnets.Decoder.forward.__code__, counts.NegativeBinomialTransformerLayer.forward.__code__]
    def evaluate(args):
        seen=set()
        def trace(frame,event,arg):
            if event=='call' and frame.f_code in watch: seen.add(frame.f_code)
        sys.setprofile(trace)
        try: w,f=panel.run(*args)
        finally: sys.setprofile(None)
        assert seen==set(watch)
        n=args[2]['counts'].shape[0]
        for x,shape in [(w,(n,15)),(f,(n,))]:
            assert type(x) is torch.Tensor and x.shape==shape and x.device.type=='cpu' and x.dtype==torch.double
            assert torch.isfinite(x).all() and x.min()>=0 and x.max()<=1
        assert (w.sum(1)-1).abs().max()<=1e-7
        return w.numpy().copy(),f.numpy().copy()
    seed=int(sys.argv[1])
    result=[]
    for i in range(len(cases)):
      trial=[]
      for rep in range(int(os.environ.get('REPS','3'))):
        args,truth=generate(seed,i,rep)
        w,f=evaluate(args)
        if i in (0,7) and rep==0:
            model,g,a=generate(seed,i,rep)[0]
            order=torch.arange(95,-1,-1)
            a['counts']=a['counts'][:,order]
            for key in ('ambient','spike'): a[key]=a[key][order]
            v,h=evaluate((model,g[order],a))
            assert np.max(abs(w-v))<=1e-6 and np.max(abs(h-f))<=1e-6
        trial.append(metrics(w,f,truth,args[2]['paths'].numpy()))
      result.append(np.mean(trial,0))
      print(i,*np.round(result[-1],6),flush=True)
    scores=np.stack(result)
    print('pooled',scores.mean(0),'worst',scores.max(0))
    print('scores',json.dumps(scores.tolist()))
    from gates import mean_cap,case_cap
    print('failing cases',np.sum(scores>case_cap,axis=0),'multiple',sum((scores>case_cap).sum(1)>=2))
    return int((scores.mean(0)<=mean_cap).all() and (scores<=case_cap).all())

with torch.no_grad():
    start=time.monotonic()
    try: reward=validate()
    except Exception:
        import traceback
        traceback.print_exc()
        reward=0
    print('reward',reward,'seconds',round(time.monotonic()-start,2),'bytes_peak',Path('/sys/fs/cgroup/memory.peak').read_text().strip())
