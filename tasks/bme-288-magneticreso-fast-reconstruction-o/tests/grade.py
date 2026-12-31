import os, sys, time, tempfile, subprocess, hashlib
import numpy as np
import torch
from pathlib import Path

torch.set_num_threads(2)
root = Path('/workspace')
sys.path[:0] = [str(Path(__file__).resolve().parent),str(root)]
import engine
from phantom import generate, profiles

LIMIT = np.array([.503,.108,.096,.237,1.13])
CAP = np.array([.63,.131,.128,.328,1.53])
REPS = 3
BASE = 114235


def metrics(scan, hidden, payload):
    n,l,j,d = scan['offsets'].shape
    c = len(scan['reference'])
    field, tissue, true, raw, inds = hidden
    cut = 8*field.size
    if len(payload)!=cut+16*n*l*c*j*c:
        raise ValueError('size')
    pred = np.frombuffer(payload[:cut],'<f8').reshape(field.shape)
    bank = np.frombuffer(payload[cut:],'<c16').reshape(n,l,c,j,c).copy()
    if not np.isfinite(pred).all() or not np.isfinite(bank).all() or np.max(abs(pred))>100 or np.max(abs(bank))>5:
        raise ValueError('physical range')
    # Taps sampling the same noise variable must be added coherently
    taps = inds.numpy()
    joint = bank.copy()
    for b in range(1,j):
        duplicate = taps[...,b]==taps[...,b-1]
        for a in range(b):
            match = duplicate & (taps[...,a]==taps[...,b])
            joint[:,:, :,a][match] += joint[:,:, :,b][match]
            joint[:,:, :,b][match] = 0
    gain2 = (abs(joint)**2).sum(axis=(2,3,4))/c
    if gain2.max()>4**2:
        raise ValueError('unstable kernel')
    out = engine.grid_data(engine.KernelBank(),torch.tensor(raw),inds,torch.tensor(bank).flatten(2))
    target = torch.tensor(true)
    args = (torch.tensor(scan['targets']),torch.tensor(scan['reference']))
    im, ref = [engine.reconstruct(z,*args) for z in [out,target]]
    def gradient(z):
        return torch.stack([z-z.roll(1,i) for i in (0,1)])
    def relative(x,y):
        return (torch.linalg.norm(x-y)/torch.linalg.norm(y)).item()
    values = np.array([np.sqrt(np.mean((pred[:,tissue>.08]-field[:,tissue>.08])**2)),
                       relative(out,target), relative(im,ref),relative(gradient(im),gradient(ref)),np.sqrt(gain2.mean())])
    if not np.isfinite(values).all():
        raise ValueError('invalid reconstruction')
    return values


def evaluate(proc):
    start = time.monotonic()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        path = folder+'/scan'
        for profile in range(len(profiles)):
            results=[]
            for i in range(REPS * (2 if profile in (4,6) else 1)):
                scan, hidden = generate([BASE,profile,i],profile)
                np.savez(path+'.npz',**scan)
                proc.stdin.write(path+'\n')
                proc.stdin.flush()
                if proc.stdout.readline()!='done\n':
                    raise ValueError('worker failed')
                with open(path+'.bin','rb') as f:
                    payload=f.read(16*1024*1024)
                os.unlink(path+'.bin')
                results.append(metrics(scan,hidden,payload))
            rows.append(np.mean(results,axis=0))
            print('regime',profile,*rows[-1],flush=True)
    pooled = np.mean(rows,axis=0)
    print('pooled',*pooled)
    print('peak',*np.max(rows,axis=0))
    print('elapsed',time.monotonic()-start)
    return np.all(pooled<=LIMIT) and np.all(np.array(rows)<=CAP)


if __name__=='__main__':
    with subprocess.Popen([sys.executable,'-B','worker.py'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,cwd=root,text=True) as proc:
        try:
            passed=evaluate(proc)
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
    sys.exit(0 if passed and proc.returncode==0 else 1)
