import sys
import os
import time
import signal
import hashlib
import subprocess
import threading
import json
from pathlib import Path
import numpy as np

sys.path.insert(0,'/tests')
from scenes import SCENES, scene

fixed = {
    'bench.py':'841c634646b4292622aa56662f3c3ab98936ea5c8ce74a6cfc8f443a15522bc3',
    'calibration.npy':'0c10bbd778858ada74a7e5d7bf07aa2e9ba680f4601745446b8da2b97617ab89',
    'pulse.py':'f6190aa6e955b5cec217ff4eb1a5741188039b6325a5c88cc7b03af96723bc70',
    'spatial.py':'f858c6b50e8371066753aee4616e532139c67942be30c33632cbd09100dd2a9b'
}
POOLED = [.155, .350, .250, .195, .255]
REGIME = [.190, .490, .330, .210, .300]
CLIP = [.9, 2.45, 2.00, 1.30]


def sources(dest):
    for name,digest in fixed.items():
        data = (Path('/workspace')/name).read_bytes()
        if name in ('pulse.py','spatial.py'):
            start,end = (b'        # '+s+b' SUBMISSION\n' for s in (b'BEGIN',b'END'))
            left,body = data.split(start)
            _,right = body.split(end)
            data = left+start+b'        raise NotImplementedError\n'+end+right
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(name)
        (dest/name).write_bytes(data)

def rate_bins(v):
    windows = np.array([v[i:i+120] for i in range(0,181,30)])
    w = (windows-windows.mean(1,keepdims=True))*np.hanning(120)
    power = abs(np.fft.rfft(w,18000))**2
    return 400+power[:,400:1801].argmax(1)

def rms(v):
    return np.sqrt(np.mean(v*v))

def score(bench,front,codec,bank,clip,raw):
    args,G,p = clip
    logits,gain,x = np.split(np.frombuffer(raw,'d'),[64,128])
    ref = args[1]
    g = bench.read_map(front,logits.reshape(8,8),ref)
    if not np.array_equal(g.ravel(),gain):
        raise ValueError('spatial mismatch')
    y,i = bench.read_signal(codec,x.copy())
    _,j = bench.read_signal(codec,p)
    r = abs(rate_bins(y)-rate_bins(p)) / 10
    return [rms(y-p), rms(np.diff(y-p))/rms(np.diff(p)),r.mean(),
            rms(bank[i]-bank[j])/bank.std(),rms((g-G)[~ref]),
            r.max(), abs(y).max(),abs(np.diff(y)).max(),abs(g-G).max()]

def monitor(proc,done,stats):
    # Account for the worker and descendants, excluding the scoring process.
    while not done.is_set():
        pending = {proc.pid}
        seen = set()
        rss = 0
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            root = Path('/proc')/str(pid)
            try:
                rss += int((root/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                for f in root.glob('task/*/children'):
                    pending.update(map(int,f.read_text().split()))
            except (OSError,IndexError):
                pass
        stats['peak_bytes'] = max(stats['peak_bytes'],rss)
        if rss>3*2**30 or time.monotonic()-start>500:
            stats['limit'] = True
            os.killpg(proc.pid,signal.SIGKILL)
            return
        done.wait(.05)

cases = []
families = {}
stats = {'peak_bytes':0}
def check(group,key,values,limits):
    ok = bool(np.all(np.asarray(values)<=limits))
    cases.append(dict(family=group,name=key,values=values,limits=limits,**{'pass':ok}))
    families[group] = families.get(group,True) and ok

def main():
    global start
    dest = Path(sys.argv[1])
    sources(dest)
    sys.path.insert(0,str(dest))
    import bench
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(0)
    front,codec = bench.WeightMapGenerator().eval(),bench.instrument()
    bank = codec.codebook.weight.detach().double().numpy()
    clips = [(name,k,scene(name,k)) for name in SCENES for k in range(3)]
    errors = []
    done = threading.Event()
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable,'-IB','/tests/infer.py'],stdin=-1,stdout=-1,
                            cwd='/workspace',start_new_session=True)
    watcher = threading.Thread(target=monitor,args=(proc,done,stats),daemon=True)
    watcher.start()
    try:
        for name,k,clip in clips:
            proc.stdin.write(b''.join(a.tobytes() for a in clip[0]))
            proc.stdin.flush()
            raw = proc.stdout.read(428*8)
            if len(raw)!=428*8:
                raise ValueError('incomplete result')
            row = score(bench,front,codec,bank,clip,raw)
            errors.append(row[:5])
            check(name,str(k),row[5:],CLIP)
            cases[-1]['errors'] = row[:5]
            if k==2:
                check(name,'mean',np.mean(errors[-3:],0).tolist(),REGIME)
        proc.stdin.close()
        if proc.wait(timeout=max(.01,500-(time.monotonic()-start))) or stats.get('limit'):
            raise ValueError('worker')
        check('pooled','mean',np.mean(errors,0).tolist(),POOLED)
    finally:
        done.set()
        watcher.join(1)
        stats['seconds'] = time.monotonic()-start
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

try:
    main()
except Exception as exc:
    print(type(exc).__name__,str(exc)[:100])
    check('execution','failure',[1],[0])
n = len(cases)
passed = sum(c['pass'] for c in cases)
result = dict(counts={'total':n,'pass':passed,'fail':n-passed},families=families,cases=cases,worker=stats)
Path('results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
Path('reward.txt').write_text('1.0\n' if n==passed==49 else '0.0\n')
