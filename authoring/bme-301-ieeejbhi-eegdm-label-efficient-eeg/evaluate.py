import hashlib, sys, time, json, resource
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from phantom import phantom, REGIMES
from encoder import Encoder
import subprocess,os

def metrics(pred,truth,weak):
    # split waveform error into loss of true deflection vs spurious signal
    kept=np.clip(pred*np.sign(truth),0,abs(truth))*np.sign(truth)
    smooth=lambda x:uniform_filter1d(x,21,axis=-1,mode='constant',cval=0.)
    d=lambda x:np.diff(x,axis=-1)
    err=pred-truth
    norm=lambda x:np.sqrt(np.sum(x*x))
    return np.array([norm(kept-truth)/norm(truth),norm(pred-kept)/norm(truth),
                     norm(d(err))/norm(d(truth)),norm(smooth(err))/norm(smooth(truth)),
                     norm(err[weak])/norm(truth[weak])])

def grade(seed,worker):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    engine=Encoder()
    rows=[]
    sha=hashlib.sha256()
    peak=slew=0.
    for j,regime in enumerate(REGIMES):
        predictions=[]; truths=[]; flags=[]
        for subject in range(8):
            raw,maps,proto,truth,weak=phantom([seed,j,subject],regime,16)
            features=engine(raw)
            worker.stdin.write(b'S')
            for arg in (features,maps,proto):
                worker.stdin.write(arg.tobytes())
            worker.stdin.flush()
            y=np.frombuffer(worker.stdout.read(truth.size*8),dtype='<f8').reshape(truth.shape)
            strength=np.max(abs(truth),axis=(1,2))
            weak=(strength>0)&(strength<=52)
            if not np.isfinite(y).all() or abs(y).max()>130 or abs(np.diff(y,axis=-1)).max()>65:
                raise ValueError("invalid voltage or slew")
            peak=max(peak,abs(y).max())
            slew=max(slew,abs(np.diff(y,axis=-1)).max())
            predictions.append(y); truths.append(truth); flags.append(weak)
        y,truth,weak=map(np.concatenate,(predictions,truths,flags))
        sha.update(y.tobytes())
        row=metrics(y,truth,weak)
        print(regime,row,flush=True)
        rows.append(row)
    p=np.mean(rows,axis=0)
    w=np.max(rows,axis=0)
    print('mean',p,'max',w)
    avg_limit=np.array([.304,.196,.393,.383,.516])
    worst_limit=np.array([.36,.270,.500,.448,.675])
    reward=float(np.all(p<=avg_limit) and np.all(w<=worst_limit))
    return dict(reward=reward,peak=peak,slew=slew,rows=np.array(rows).tolist(),mean=p.tolist(),worst=w.tolist(),digest=sha.hexdigest())

def main(seed):
    with subprocess.Popen([sys.executable,'/check/worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          env={**os.environ, 'PYTHONPATH':'/workspace','seed':'','variant':''}) as worker:
        try:
            result=grade(seed,worker)
            worker.stdin.close()
            if worker.wait(timeout=20):
                raise ValueError("worker failed")
            return result
        finally:
            if worker.poll() is None:
                worker.kill()

if __name__=='__main__':
    start=time.monotonic()
    try:
        result=main(int(sys.argv[1]))
    except Exception as e:
        import traceback
        traceback.print_exc()
        result=dict(error=repr(e),reward=0.)
    result.update(seconds=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(result),flush=True)
