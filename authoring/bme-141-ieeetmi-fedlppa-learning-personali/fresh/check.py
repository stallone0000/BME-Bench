import hashlib
import io
from itertools import chain
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.append(str(here))
if hashlib.sha256(Path('/workspace/context.py').read_bytes()).hexdigest() != '7b1d896a08107c1051aaa54a29985c570ae3a233c8a03210f30f8fecc4d0b3c6':
    raise ValueError('frozen module changed')
import types
context = types.ModuleType('context')
exec(compile(Path('/workspace/context.py').read_bytes(), 'context.py', 'exec'),context.__dict__)
sys.modules['context'] = context
from phantoms import federation, STRESS

# Binary geometric scores. Bounds are in fractions and pixel units.
POOL = np.array([.00240,.00465,.225,.120,1.685])
WORST = np.array([.00312,.00673,.301,.160,1.760])
SEED = 24197216140


def audit(case, w, d, truth):
    if not np.isfinite(w).all() or not np.isfinite(d).all() or w.min()<0 or w.max()>1:
        raise ValueError('invalid gates or correction')
    gate = torch.tensor(w,requires_grad=True)
    x, base, local, remote, labels = [torch.from_numpy(case[k]) for k in
                                      ('x','base','local','remote','labels')]
    r = torch.arange(labels.shape[-1],dtype=torch.float64)+.5
    def contours(head):
        return base + torch.einsum('nak,hjk->hnaj',x,head)
    def logits(head):
        return (contours(head).unsqueeze(-1)-r)/1.25
    prior = logits(remote).sigmoid()
    pseudo = (.78*prior[0]+.22*prior[1] > .5).double()
    seen = labels!=-1
    target = torch.where(seen, labels.double(), pseudo)
    weight = torch.where(seen, 1./seen.sum().double(), .055/float(base.numel()))
    param = local+(remote-local)*gate
    ce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits(param), target.expand((2,)+target.shape),reduction='none')
    v = contours(param)
    loss = (ce*weight).sum()/2 + .012*((gate-.60)**2).sum() + .02*((v[0]-v[1])**2).mean()
    loss.backward()
    residual = (gate-(gate-gate.grad).clip(0,1)).abs().max().item()
    p = (.78*v[0]+.22*v[1]).detach().numpy()+d
    valid = p.min()>=1.-1.e-8 and p.max()<=len(r)-1+1.e-8 and (p[...,0]-p[...,1]).min()>=2.-1.e-8
    margin = (torch.tensor(p)[...,None]-r)*(2*labels-1)
    valid = valid and (margin[seen]>=.05-1.e-8).all().item()
    err = np.abs(p-truth)
    # Pixel area in equal-angle sectors is proportional to squared radius.
    dice_loss = np.abs(p**2-truth**2).sum(1)/((p**2+truth**2).sum(1))
    tail = np.quantile(err,.95,axis=(1,2),method='linear')
    rim = np.sqrt(((np.diff(p-truth,axis=2))**2).mean((1,2)))
    move = np.sqrt((d**2).mean((1,2)))
    return np.column_stack([dice_loss,tail,rim,move]), residual, valid


def call(proc, case):
    stream = io.BytesIO()

    for name in ('image','sigma','mixing','x','base','local','remote','labels'):
        np.lib.format.write_array(stream,case[name],allow_pickle=False)
    proc.stdin.write(b'+' + stream.tell().to_bytes(8,'little') + stream.getvalue())
    proc.stdin.flush()
    sizes = [case[k].size for k in ('local','base')]
    raw = proc.stdout.read(sum(sizes)*8)
    if len(raw)!=sum(sizes)*8:
        raise ValueError('candidate failed')
    return [a.reshape(case[k].shape) for a,k in zip(np.split(np.frombuffer(raw,'d'),[sizes[0]]),('local','base'))]


def run():
    start = time.monotonic()
    torch.set_num_threads(1)
    scores = []
    ok = True
    peak = 0.
    proc = subprocess.Popen([sys.executable,'-I','-B',str(here/'worker.py')],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for j in range(len(STRESS)):
            group = []
            safe = True
            residual = 0.
            for case,truth in chain(federation(SEED,j), federation(SEED+1,j)):
                w,d = call(proc, case)
                result,kkt,valid = audit(case,w,d,truth)
                group.append(result)
                safe &= valid
                residual = max(residual,kkt)
            row = np.concatenate(group).mean(0)
            print('regime',j,*('%.9f'%v for v in row),'KKT', '%.3g'%residual,'safe',safe,flush=True)
            peak = max(peak,residual)
            ok &= bool(safe and residual<=1e-5 and np.all(row<=WORST))
            scores.append(row)
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('worker exit')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    pooled = np.mean(scores,0)
    print('pooled',*('%.9f'%v for v in pooled),'KKT',peak)
    print('elapsed',round(time.monotonic()-start,3))
    peak_file = Path('/sys/fs/cgroup/memory.peak')
    if peak_file.is_file():
        print('memory_peak',peak_file.read_text().strip())
    return ok and np.all(pooled<=POOL)


if __name__=='__main__':
    sys.exit(0 if run() else 1)
