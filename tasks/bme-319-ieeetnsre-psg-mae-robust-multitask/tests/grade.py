import sys
import time
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch

sys.path[:0] = ['/tests','/workspace']
from phantom import generate, PROFILES
from model.losses import loss_cont, sim_loss, loss_recon_val
from model.PSG_Decoder import PSG_Decoder

SEED = 63190531
N = 144
LIMITS = np.array([.00569,.00512,.00440,.0287,.0306])
WORST = np.array([.01012,.00915,.00813,.050,.0424])


def scores(out, truth, mask):
    rec = out.sum(1)
    by_channel, _ = loss_recon_val(truth, rec)
    ref = truth[:,None]*mask
    sim = sum(sim_loss(ref[:,i],out[:,i]) for i in range(2))/2
    def terms(y):
        return loss_cont(y[:,0],y[:,1],detail=True)
    contrast = (terms(ref) - terms(out)).abs().mean()
    def rms(x):
        return x[:,4].reshape(-1,10,300).double().square().mean(-1).sqrt()
    a, b = rms(truth), rms(rec)
    pairs = (a[:,:,None] <= .25) & (a[:,None,:] >= .90)
    inversions = pairs & (b[:,:,None] >= b[:,None,:])
    return (np.array([np.mean(by_channel[:3]), *by_channel[3:], sim.item(), contrast.item()]),
            int(inversions.sum()), int(pairs.sum()))


def main(seed=SEED, n=N):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(20)
    decoder = PSG_Decoder().eval()
    metrics, refs = [], []
    bad = total = 0
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        path = Path(folder)
        for i in range(len(PROFILES)):
            x, m, w, truth = generate(seed,i,n)
            np.savez(path/f'x{i}',x=x.numpy(),m=m.numpy(),w=w.numpy())
            refs.append((m,truth))
        print('generated',time.monotonic()-start,flush=True)
        subprocess.run([sys.executable,'-I','/tests/predict.py',folder,str(n),str(len(PROFILES))], check=True)
        for i,(mask,truth) in enumerate(refs):
            z = torch.from_numpy(np.load(path/f'z{i}.npy'))
            assert z.shape == (n*2,5,2400) and z.dtype == torch.float32 and z.isfinite().all()
            y = decoder(z).reshape_as(mask)*mask
            assert y.isfinite().all()
            values, inversions, pairs = scores(y,truth,mask)
            metrics.append(values)
            bad += inversions
            total += pairs
            print(i,values,'inversions',inversions,pairs,flush=True)
    mean = np.mean(metrics,axis=0)
    print('pool',mean,'worst',np.max(metrics,axis=0),'reversals',bad,total)
    peak = Path('/sys/fs/cgroup/memory.peak')
    print('seconds',time.monotonic()-start,'peak bytes',peak.read_text().strip() if peak.exists() else 'n/a')
    return bad == 0 and (mean <= LIMITS).all() and (metrics <= WORST).all()


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
