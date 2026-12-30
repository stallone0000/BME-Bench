import json, os, sys, subprocess, threading, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/tests')
from core import Readout
from camera import recording

LIMITS = [
 [.0467,.0127,.0068,.1411,.0312],[.0467,.0205,.0114,.1587,.0474],
 [.0455,.0149,.0098,.1184,.0354],[.0470,.0278,.0126,.2306,.0734],
 [.0460,.0145,.0108,.1113,.0312],[.0455,.0194,.0099,.1461,.0525],
 [.0459,.0131,.0067,.1347,.0308],[.0456,.0141,.0118,.1035,.0274],
 [.0478,.0218,.0087,.2168,.0565],[.0472,.0183,.0111,.1285,.0461],
 [.0466,.0189,.0135,.1239,.0453],[.0484,.0221,.0182,.1363,.0492],
 [.0466,.0187,.0113,.1458,.0474]]
names = ['regional','pulse','slope','rate','blackout']
workers = []
peak = 0
def monitor():
    global peak
    while True:
        total = 0
        for pid in [os.getpid()]+[p.pid for p in workers]:
            try:
                for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                    if line.startswith(('Pss:', 'SwapPss:')):
                        total += int(line.split()[1])
            except OSError:
                try:
                    total += int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
                except OSError:
                    pass
        peak = max(peak,total)
        if peak > 3*1024**2:
            for p in workers:
                p.kill()
            return
        time.sleep(.1)

def launch(name,uid):
    path = Path('/workspace',name+'.py')
    assert path.is_file() and not path.is_symlink()
    source = path.read_bytes()
    proc = subprocess.Popen([sys.executable,'-IB','-c',Path('/tests/worker.py').read_text(),name],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        user=uid,group=uid,extra_groups=[],cwd='/',env={**os.environ,'HOME':'/nonexistent'})
    workers.append(proc)
    proc.stdin.write(str(len(source)).encode()+b'\n'+source)
    proc.stdin.flush()
    return proc

def stream(proc,data,width):
    result = np.empty((840,width))
    for i,obs in enumerate(data):
        proc.stdin.write(obs.tobytes())
        proc.stdin.flush()
        result[i] = np.frombuffer(proc.stdout.read(8*width),np.float64).reshape(width)
    assert np.isfinite(result).all()
    return result

@torch.no_grad()
def run():
    assert Path('/workspace/core.py').read_bytes() == Path('/tests/core.py').read_bytes()
    torch.set_num_threads(1)
    readout = Readout().double().eval()
    head = launch('spatial',60001)
    tracker = launch('temporal',60002)
    threading.Thread(target=monitor,daemon=True).start()
    groups = [[] for _ in LIMITS]
    for index in np.random.default_rng(7791).permutation(48):
        row,rep = divmod(int(index),4)
        frames,a,z,bpm = recording(row,rep)
        logits = stream(head,frames,64)
        assert abs(logits).max() <= 40
        features,weights = readout(torch.from_numpy(frames),torch.from_numpy(logits.reshape(-1,8,8)))
        w = weights.numpy().reshape(840,64)
        assert w.max() <= .16+1e-10
        pred = stream(tracker,features.numpy(),2)
        assert abs(pred[:,0]).max() <= 3 and 45 <= pred[:,1].min() <= pred[:,1].max() <= 150
        live = features.numpy()[120:834,3].astype(bool)
        err = pred[125:,0]-z[119:834]
        stats = [(w*a**2).sum(1)[120:834][live],err[1:]**2,np.diff(err)**2,
                 abs(pred[126:,1]-bpm[120:834]),err[1:][~live]**2]
        groups[row].append(stats)
        groups[-1].append(stats)
    for p in workers:
        p.stdin.close()
        assert p.wait(timeout=10)==0 and not p.stdout.read()
    assert peak <= 3*1024**2
    for r,group in enumerate(groups):
        for k,parts in enumerate(zip(*group)):
            mean = np.concatenate(parts).mean()
            scores[r,k] = float(mean if k==3 else np.sqrt(mean))

scores = {}
start = time.monotonic()
failure = None
try:
    run()
except Exception as ex:
    failure = type(ex).__name__
finally:
    for proc in workers:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
cases = [dict(family='execution',name='interface',error=failure,**{'pass':failure is None})]
for r,limits in enumerate(LIMITS):
    for k,limit in enumerate(limits):
        value = scores.get((r,k))
        cases.append(dict(family=f'R{r+1:02}' if r<12 else 'pooled',name=names[k],value=value,
                          limit=limit,**{'pass':value is not None and value<=limit}))
def counts(items):
    n = sum(c['pass'] for c in items)
    return {'total':len(items),'pass':n,'fail':len(items)-n}
summary = counts(cases)
families = {f:counts([c for c in cases if c['family']==f]) for f in sorted({c['family'] for c in cases})}
Path('results.json').write_text(json.dumps(dict(counts=summary,families=families,cases=cases,
    peak_kib=peak,elapsed=time.monotonic()-start),indent=2))
Path('reward.txt').write_text('0.0\n' if summary['fail'] else '1.0\n')
