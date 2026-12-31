import hashlib
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, '/tests')
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from phantom import N, COUNT, SITES, generate

SEED = 758231942
CAP = np.array([.080,.090,.140,.314,.196,.201])
LOCAL = np.array([.093,.106,.178,.503,.255,.475])
torch.set_num_threads(2)
source = Path('/workspace/utils_builder.py').read_bytes().split(b'# Editable projection layer')[0]
if hashlib.sha256(source).hexdigest() != '9c4882023424145521767dfda281f8b3ece5cc54f011c5cd883f00a63c5094cd':
    raise RuntimeError('fixed evaluator changed')
fixed = {}
exec(source, fixed)
model = fixed['Alignment']()

def score(w, site, rep):
    beats, reports, truth, idx = generate(SEED, site, rep)
    w.stdin.write(beats.tobytes())
    w.stdin.write(reports.tobytes())
    w.stdin.flush()
    raw = w.stdout.read(N*6*8)
    if len(raw)!=N*6*8:
        raise ValueError("incomplete projection output")
    x,y = np.frombuffer(raw,'<f4').reshape(2,N,6).copy()
    if not np.all(np.isfinite([x,y])) or np.max(np.abs([x,y]))>4:
        raise ValueError('inadmissible projections')
    logits, ce, geometry = model.evaluate(torch.from_numpy(x),torch.from_numpy(y[idx]))
    cost = -logits.numpy()[:,np.argsort(idx)]
    picked = linear_sum_assignment(cost)[1]
    confidence = torch.minimum(logits.softmax(0).diag(), logits.softmax(1).diag()).numpy()
    review = (picked != idx) | (confidence < .65)
    ref = torch.tensor(truth,dtype=torch.float32)
    dx = model.evaluate(torch.from_numpy(x),ref)[2]
    dy = model.evaluate(torch.from_numpy(y[idx]),ref)[2]
    discrepancy = (geometry + dx + dy)/3
    delta = abs(x-truth)
    missing = np.isnan(reports[idx])
    return np.array([delta[:,:3].mean(),delta[:,3:].mean(),np.average(abs(y[idx]-truth),weights=1+2*missing),
                     ce.item(),discrepancy.item(),review.mean()])

def aggregate(rows):
    mean = np.mean(rows, axis=0)
    mean[4] = np.sqrt(mean[4])
    return mean

def main():
    results = []
    with subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py',str(len(SITES)*COUNT)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as w:
        try:
            for site in range(len(SITES)):
                rows = [score(w,site,k) for k in range(COUNT)]
                values = aggregate(rows)
                results.append(values)
                print(site, *values, flush=True)
            w.stdin.close()
            if w.stdout.read(1) or w.wait()!=0:
                raise ValueError('worker exit')
        finally:
            if w.poll() is None:
                w.kill()
    avg = np.mean(results,axis=0)
    avg[4] = np.sqrt(np.mean(np.array(results)[:,4]**2))
    print('mean',*avg)
    print('peak',*np.max(results,axis=0))
    second = sorted(v[4] for v in results)[-2]
    print("second geometry", second)
    return np.all(avg<=CAP) and np.all(np.array(results)<=LOCAL) and second<=.222

if __name__ == '__main__':
    sys.exit(0 if main() else 1)
