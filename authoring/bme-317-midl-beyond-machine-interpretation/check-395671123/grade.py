from pathlib import Path
import hashlib
import subprocess
import sys
import time
import numpy as np
import types
sys.path.insert(0,str(Path(__file__).parent))
from phantom import simulate, S, N, B, profiles

SEED = 395671123
LIMIT = np.array([.079,.133,.104,.780,.805])
LOCAL = np.array([.095,.152,.120,.735,.790])
def load_reader():
    fixed = {}
    for row in Path('/tests/locked').read_text().splitlines():
        digest, size, name = row.split()
        data = Path(name).read_bytes()
        fixed[name] = data[:int(size)]
        if hashlib.sha256(data[:int(size)]).hexdigest()!=digest or (name=='stream.py' or name=='reader.py') and len(data)!=int(size):
            raise ValueError('Changed fixed source: '+name)


    objective = types.ModuleType("ecg_loss")
    exec(fixed["ecg_loss.py"], objective.__dict__)
    sys.modules["ecg_loss"] = objective
    head = types.ModuleType("reader")
    exec(fixed["reader.py"], head.__dict__)
    return head.predict


def grade(p, i, predict):
    raw, marks, clean, labels, vendor = simulate(SEED,i)
    p.stdin.write(bytes([N]))
    for x in (raw,marks):
        p.stdin.write(x.tobytes())
    p.stdin.flush()
    def receive(j):
        cols = p.stdout.read(1)[0]
        shape = (N,B,12,156) if j == 0 else (N,cols)
        return np.frombuffer(p.stdout.read(8*int(np.prod(shape))),dtype='<f8').reshape(shape)
    beats, *features = [receive(j) for j in range(3)]
    if beats.shape != (N,B,12,156) or not np.isfinite(beats).all() or np.max(abs(beats))>5:
        raise ValueError("invalid waveform")
    a,b,c,d,e,f = beats.transpose(2,0,1,3)[:6]
    if max(np.max(abs(v)) for v in (b-a-c, d+(a+b)/2, e-a+b/2, f-b+a/2))>1e-5:
        raise ValueError("limb inconsistency")
    y = beats[S:]
    def rel(z,x):
        return np.linalg.norm(z-x)/np.linalg.norm(x.astype(float))
    q = slice(42,81)
    flank = np.r_[0:42,81:156]
    metrics = [rel(y[...,q],clean[...,q]),rel(y[...,flank],clean[...,flank]),
               rel(np.diff(y[...,q]),np.diff(clean[...,q].astype(float)))]
    mass = []
    for j,z in enumerate(features):
        if z.ndim!=2 or z.shape[0]!=N or not 1<=z.shape[1]<=96 or not np.isfinite(z).all() or abs(z).max()>10:
            raise ValueError("invalid descriptors")
        prob = predict(z,labels[:S,j],vendor[:S,j])
        mass.append(prob[np.arange(N-S),labels[S:,j]])
    mass = np.array(mass).T
    agree = labels[S:]==vendor[S:]
    for mask in (~agree,agree):
        metrics.append(mass[mask].mean())
    return np.array(metrics)


def passed(x, limits):
    return (x-limits)*[1,1,1,-1,-1] <= 0


def main():
    predict = load_reader()
    t0=time.monotonic()
    rows=[]
    with subprocess.Popen([sys.executable,'-B','stream.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for i in range(len(profiles)):
                v = grade(p,i,predict)
                print(i,*v,passed(v,LOCAL).astype(int).tolist(),flush=True)
                rows.append(v)
            p.stdin.close()
            if p.wait()!=0:
                return False
        finally:
            if p.poll() is None:
                p.kill()
    totals=np.mean(rows,0)
    print('pooled',*totals,passed(totals,LIMIT).astype(int).tolist())
    print('seconds',time.monotonic()-t0)
    return passed(totals,LIMIT).all() and passed(np.array(rows),LOCAL).all()

if __name__=='__main__':
    sys.exit(0 if main() else 1)
