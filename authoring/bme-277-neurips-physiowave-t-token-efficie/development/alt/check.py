import sys, hashlib, tempfile, subprocess, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phantom import session, ROUTES

NAMES = ['gap','fault','intact','clock','shape','trust']
POOL = np.array([.20,.20,.10,.50,.25,.07])
WORST = POOL*1.3
SEED = 893501
torch.manual_seed(0)
torch.set_num_threads(2)

def rms(x):
    return np.sqrt(np.mean(x.astype(float)**2))

@torch.no_grad()
def score(route,y,q,h):
    fs,x,m,target,bad,trust,shift = route
    if y.shape!=x.shape or q.shape!=m.shape or not np.isfinite(y).all() or not np.isfinite(q).all():
        raise ValueError('shape or finiteness')
    if (q[m]!=0).any() or q.min()<0 or q.max()>1 or np.abs(y).max()>10:
        raise ValueError('range or missing reliability')
    if h.shape!=x.shape[:2] or not np.isfinite(h).all() or np.abs(h).max()>fs//24 or h[:12].any() or h[:,:x.shape[1]*2//3].any():
        raise ValueError('clock')
    operator = Mixer(fs).eval()
    def representation(z):
        return operator.tokens(torch.from_numpy(z.astype('f'))).numpy().reshape(*m.shape,-1)
    err = (y.astype(float)-target).reshape(*m.shape,-1)
    satellite = ~(m|bad)
    satellite[:12] = False
    satellite[:,:x.shape[1]*2//3] = False
    eligible = ((~m).sum(-1)>=4)
    eligible[:12] = False
    eligible[:,:x.shape[1]*2//3] = False
    clock = np.minimum(5,1000*np.abs(h.astype(float)-shift)/fs)[eligible].mean()
    folded = representation(y)-representation(target)
    return np.array([rms(err[m]), rms(err[bad]), np.mean(err[satellite]**2),
                     clock, rms(folded[m|bad]), np.mean(abs(q[~m]-trust[~m]))])

def evaluate(seed):
    start = time.monotonic()
    src = Path('/workspace/frontend.py').read_bytes()
    prefix = src.split(b'    # BEGIN SUBMISSION\n')[0]
    if hashlib.sha256(prefix).hexdigest()!='509518e72200d563d2e761e77e572e257002debe2856fde2399bff3089df809f' or hashlib.sha256(src).hexdigest()=='ab28b1af3a27a3cb9255a2467c3228967f352643cc9d1b038342b7a888ad3b59':
        raise ValueError('frozen operator changed or starter untouched')
    exec(compile(prefix,'frozen','exec'), globals())
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        sessions = [session(seed+rep,i) for i in range(len(ROUTES)) for rep in range(2)]
        for i,(fs,x,m,*_) in enumerate(sessions):
            xx = apply_patch_mask_to_signal(torch.from_numpy(x),torch.from_numpy(m.reshape(len(m),-1)),fs//2)
            np.savez(tmp/f'input{i}.npz', rate=fs, x=xx.numpy(), missing=m)
        subprocess.run([sys.executable,'-IB',str(Path(__file__).with_name('worker.py')),str(len(sessions))],
                       cwd=work, check=True, timeout=500)
        results = []
        for i in range(len(sessions)):
            y,q,h = [np.load(tmp/f'{k}{i}.npy',allow_pickle=False) for k in ('y','q','h')]
            row = score(sessions[i],y,q,h)
            results.append(row)
    results = np.array(results).reshape(len(ROUTES),2,-1).mean(1)
    for i,row in enumerate(results):
        print('route',i,*[f'{v:.7f}' for v in row],flush=True)
    mean = np.mean(results,axis=0)
    worst = np.max(results,axis=0)
    for title,values in [('mean',mean),('worst',worst)]:
        print(title,*[f'{v:.8f}' for v in values])
    print('seconds',round(time.monotonic()-start,3),flush=True)
    return bool(np.all(mean<=POOL) and np.all(worst<=WORST))

if __name__=='__main__':
    if evaluate(SEED):
        Path('/logs/verifier/reward.txt').write_text('1.0\n')
