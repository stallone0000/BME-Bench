from pathlib import Path
import subprocess
import tempfile
import sys
import hashlib
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phantom import case, PROFILES


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified():
    root = Path('/workspace')
    prefix = (root/'circuit.py').read_text().split('    # Editable receiver starts here\n')[0]
    digest = hashlib.sha256(prefix.encode()+(root/'receive.py').read_bytes()).hexdigest()
    require(digest=='b5adc43871b65bf74d895fbef9b637d18cdf0ce64db1c87504fe125391dcf2ab','instrument integrity')
    return prefix


def measure(decoder, answer, x, montage):
    import torch
    require(answer.shape==(9,len(x),8) and answer.dtype==np.float64,'shape or type')
    require(np.isfinite(answer).all() and np.abs(answer).max()<=32.,'signal range')
    mean,paths = answer[0],answer[1:]
    require(np.max(np.abs(paths.mean(0)-mean))<=1e-8,'centering')
    err = mean-x
    losses = [np.mean(err**2),np.mean(err.reshape(-1,8,8).mean(1)**2),np.mean(np.diff(err,axis=0)**2)]
    with torch.inference_mode():
        taps = decoder.observe(torch.tensor(np.concatenate((x[None],paths)),dtype=torch.float32),
                               torch.tensor(montage,dtype=torch.float32))
        for tap in taps:
            z = tap.reshape(9,-1).double()
            losses.append(float((z[0]-z[1:].mean(0)).square().mean()))
    return np.array(losses)


def grade(seed):
    start = time.monotonic()
    prefix = verified()
    with tempfile.TemporaryDirectory() as directory:
        cases = []
        for i in range(len(PROFILES)):
            data,x = case(i,seed)
            name = Path(directory)/str(i)
            np.savez(name.with_suffix('.npz'),**data)
            cases.append((name.with_suffix('.npy'),x,data['montage']))
        subprocess.run([sys.executable,'-B','/workspace/receive.py',directory],
                       check=True,timeout=480,cwd='/workspace')
        print('receiver seconds', round(time.monotonic()-start,3),flush=True)
        import torch
        torch.set_num_threads(2)
        ns = {}
        exec(prefix,ns)
        decoder = ns['DualBlock']()
        scores = []
        for i,(path,x,m) in enumerate(cases):
            require(path.is_file() and not path.is_symlink() and path.stat().st_size<=9*x.nbytes+4096,
                    'output size')
            score = measure(decoder,np.load(path,allow_pickle=False,mmap_mode='r'),x,m)
            print(i,*score,flush=True)
            scores.append(score)
        avg = np.mean(scores,0)
        print('mean',*avg)
        print('max',*np.max(scores,0))
        print('seconds', round(time.monotonic()-start,3))
        return np.all(avg<=POOL) and np.all(scores<=LIMIT)


POOL = np.zeros(6)
LIMIT = np.zeros(6)
if __name__ == '__main__':
    sys.exit(0 if grade(218363) else 1)
