import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
from reference import Reference
from phantom import CASES, sample
from metrics import scores

torch.set_num_threads(2)
torch.manual_seed(182)
AVG = [1]*5
MAX = [1]*5

def check(test,msg):
    if not test:
        raise ValueError(msg)

def verify(seed,worker,tmp):
    def candidate(mode,args,shapes):
        torch.save((mode,args),tmp)
        worker.stdin.write(tmp+'\n')
        worker.stdin.flush()
        check(worker.stdout.readline()=='done\n','candidate failed')
        check(os.stat(tmp).st_size<4000000,'excessive output')
        ret=torch.load(tmp,weights_only=True,map_location='cpu')
        check(len(ret)==2,'arity')
        for x,shape in zip(ret,shapes):
            check(x.shape==shape and x.dtype==torch.float32 and x.isfinite().all(),'output format')
        return ret
    ref=Reference()
    for n in [3,7,10,13]:
        x=(torch.randn(1,19,n,200)*.08).requires_grad_()
        mask=torch.rand(1,19,n)<.32 if n!=10 else None
        v=torch.randn_like(x)
        out=ref(x,mask)
        grad=torch.autograd.grad((out*v).sum(),x)[0]
        ans=candidate('check',(x.detach(),mask,v),[x.shape]*2)
        for value,target,label in zip(ans,(out,grad),('encoder','adjoint')):
            check((target-value).norm()<=3e-5*target.norm(),label+' mismatch')
        if mask is not None:
            check(torch.count_nonzero(ans[1][mask])==0,'mask leakage')
    rows=[]
    for i in range(len(CASES)):
        args,y,z=sample(i,seed,ref)
        x,code=candidate('recover',args,[y.shape,z.shape])
        mask=args[1]
        check(torch.equal(x[~mask],y[~mask]),'visible data changed')
        check(x.mean(1).abs().max()<=1e-6,'reference drift')
        check(x.abs().max()<=1.,'range')
        expected=ref(x)[...,:16]
        check((expected-code).norm()<=3e-5*expected.norm(),'telemetry inconsistent')
        row=scores(x,expected,y,z,mask)
        print('case',i,row,flush=True)
        rows.append(row)
    errors=torch.tensor(rows,dtype=torch.double)
    avg=errors.mean(0)
    worst=errors.amax(0)
    print('summary', json.dumps(dict(mean=avg.tolist(),worst=worst.tolist())),flush=True)
    return bool((avg<=torch.tensor(AVG,dtype=torch.double)).all() and
                (worst<=torch.tensor(MAX,dtype=torch.double)).all())

def main():
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        with subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py'],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,text=True,cwd='/workspace') as worker:
            try:
                ok=verify(9462,worker,directory+'/data.pt')
            finally:
                worker.terminate()
    print('seconds',time.monotonic()-start)
    peak=Path('/sys/fs/cgroup/memory.peak')
    if peak.exists(): print('memory.peak',peak.read_text().strip())
    return ok

if __name__=='__main__':
    sys.exit(0 if main() else 1)
