import hashlib

from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np

workspace = Path('/workspace')
CHECKSUMS = {'motion.py': 'f9e03ca65b80ec98fc5216a77eb3dff6c4f06f730e0bcd40e4bd87c6a810b1f4', 'layers.py': 'a437086db73dc020b5b6c75c351dd1ecd34409529b2a7ed19b244d80b1e28ad5', 'field.py': '02c00f6fad4b9db62236439f19a2f456e40b7aef6e223c06d070d8f674970a5b', 'gradients.py': '322b9f7a425fe3e3039fa897e1eafb6487ca50564e43b4b13c1493f1c3fe07b7', 'chords.py': '996bdf14092cf9256144b3b47616d169757c7dfae111252f512e4f9802ef4c43'}
for src, digest in CHECKSUMS.items():
    equal = hashlib.sha256((workspace/src).read_bytes()).hexdigest()==digest
    if equal == (src=='motion.py'):
        raise ValueError('Implement motion.py and retain the supplied decoder')

sys.path.append(str(workspace))
sys.path.insert(0,str(Path(__file__).parent))
import torch
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
from field import Motion, D
from gradients import xy_strain_to_rc
from chords import calculate_all_strains
from phantom import generate, PROFILES

LIMIT = np.array([.162, .469, 2.05, 1.015, 1.20])
WORST = np.array([.199, .640, 2.46, 1.24, 1.47])
SEED = 61409
N = 8


def evaluate(model,case,truth,z):
    tracks,probe,E = truth
    points = case['points']
    times = case['times']
    all_points = np.vstack([points,probe])
    d,e,f = model.render(all_points,z,case['radii'],times)
    J = np.linalg.det(f)
    pred = np.concatenate([points[None],points+d[:,:168]])
    rim = pred.reshape(7,24,7,2)
    a,b = rim[:,:,:-1], rim[:,:,1:]
    c,l = np.roll(a,-1,1), np.roll(b,-1,1)
    def cross(x,y):
        return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    safe = (J.min()>=.65 and J.max()<=1.4 and
            (cross(b-a,c-a)>0).all() and (cross(c-l,b-l)>0).all()
            and np.abs(pred).max()<=47.5)
    err = pred-tracks
    pos = np.sum(err[1:]**2,axis=-1).mean()
    speed = np.diff(err,axis=0)/np.diff(times)[:,None,None]
    vel = np.sum(speed**2,axis=-1).mean()
    _,_,rr,cc = calculate_all_strains(np.stack([pred,tracks]).transpose(0,1,3,2))
    global_err = np.stack([rr[0,1:,0]-rr[1,1:,0],cc[0,1:,-1]-cc[1,1:,-1]])
    local = xy_strain_to_rc(probe,e[:,168:]-E)
    return np.array([pos,1e4*np.mean(global_err**2),1e4*np.mean(local[:,:,0,0]**2),
                     1e4*np.mean(local[:,:,1,1]**2),vel]),safe,(J.min(),J.max())


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = Motion()
    rows = []
    digest = hashlib.sha256()
    safe = True
    worker = Path(__file__).with_name('worker.py')
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
            [sys.executable,'-IB',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            for i in range(len(PROFILES)):
                batch = []
                bounds = []
                for j in range(N):
                    case,truth = generate([SEED,i,j],i)
                    name = tmp+'/scan.npz'
                    np.savez(name,**case)
                    proc.stdin.write((name+'\n').encode())
                    proc.stdin.flush()
                    z = np.frombuffer(proc.stdout.read(6*D*8),dtype=np.float64).reshape(6,D)
                    assert np.isfinite(z).all()
                    digest.update(z.tobytes())
                    scores,ok,det = evaluate(model,case,truth,z)
                    safe &= ok
                    bounds.append(det)
                    batch.append(scores)
                rows.append(np.mean(batch,axis=0))
                print(i,np.sqrt(rows[-1]),'J',np.min(bounds),np.max(bounds),
                      'time',round(time.monotonic()-start,2),flush=True)
            proc.stdin.close()
            assert proc.wait(timeout=15)==0
        finally:
            if proc.poll() is None:
                proc.kill()
    scores = np.sqrt(np.array(rows))
    pooled = np.sqrt(np.mean(rows,axis=0))
    print("code digest",digest.hexdigest())
    print('pooled',pooled,'worst',scores.max(0),'safe',safe)
    return safe and (scores<=WORST).all() and (pooled<=LIMIT).all()


if __name__=='__main__':
    sys.exit(0 if main() else 1)
