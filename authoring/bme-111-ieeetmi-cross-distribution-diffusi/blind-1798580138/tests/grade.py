import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np

sys.path[:0] = ['/tests', os.getcwd()]
from scans import families, repeats, exam, acquire, response, project
from sampler import Sampler

names = ('attenuation','temporal','section','calibration','projection')
regional = np.array([0.00180,0.001092,0.000934,0.002023,0.0119])
pooled = np.array([0.00170,0.00090,0.000855,0.00174,0.01065])
out = Path('/logs/verifier')
cases = []
peak = 0


def monitor(proc):
    global peak
    while proc.poll() is None:
        rss = 0
        for path in Path('/proc').glob('[0-9]*/statm'):
            try:
                rss += int(path.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError, IndexError):
                continue
        peak = max(peak,rss)
        if peak > 3*1024**3:
            os.killpg(proc.pid,signal.SIGKILL)
            return
        time.sleep(.1)


def rms(x):
    return np.sqrt(np.mean(x*x))


def evaluate(i, proc, sampler, data, x, d, c, clean):
    buf = io.BytesIO()
    np.savez(buf,**{k:v for k,v in data.items() if k not in ('rays','mask')})
    proc.stdin.write(buf.tell().to_bytes(8,'little')+buf.getvalue())
    rng = np.random.default_rng(83049+i)
    m = data['mask']
    locked = ~data['valid'].any(2)
    state = np.zeros_like(x)
    errors = np.zeros(2)
    def send(a):
        proc.stdin.write(a.astype('<f8').tobytes())
        proc.stdin.flush()
    def receive(shape):
        binary = proc.stdout.read(int(np.prod(shape))*8)
        a = np.frombuffer(binary,'<f8').reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError('nonfinite')
        return a
    for stage in range(4):
        send(state)
        z,dr,b,t,g = map(receive,(x.shape,d.shape,c.shape,(),()))
        if (z.min()<0 or z.max()>2.5 or z[:,~m].any() or abs(dr).max()>.4
                or not np.array_equal(dr[locked],d[locked]) or abs(b).max()>1.5
                or t not in (0,1) or not 0<=g<=1.5):
            raise ValueError('physical bounds')
        f = rng.standard_normal(x.shape)
        send(f)
        a = receive(clean.shape)
        h = rng.standard_normal(clean.shape)
        send(h)
        at = receive(x.shape)
        ref = response(project(data,f),dr)
        back = np.stack([r.T @ u.flatten() for r,u in
                         zip(data['rays'], response(h,dr,True))]).reshape(x.shape)
        errors = np.maximum(errors,[abs(a-ref).max(),abs(at-back).max()])
        state = sampler.advance(z,m,stage,int(t),float(g))
    pred, memory = acquire(data,state,dr,b,data['memory'])
    return state,dr,b,pred,memory,errors


def trial(i,proc,sampler):
    errors = np.zeros(2)
    images, shifts, stripes, residuals = [], [], [], []
    for epoch,(data,x,d,c,clean) in enumerate(exam(i)):
        mask = data['mask']
        if not epoch:
            memory = np.ones((2,len(c)))
            z, offsets = np.zeros_like(x), np.zeros_like(c)
        data.update(memory=memory,reference=z,flat=offsets)
        z,dr,offsets,pred,memory,probes = evaluate(
            2*i+epoch,proc,sampler,data,x,d,c,clean)
        images.append((z-x)[:,mask])
        shifts.append((dr-d).ravel())
        stripes.append(offsets-c)
        residuals.append((pred-clean).ravel())
        errors = np.maximum(errors, probes)
    e = np.stack(images)
    values = np.array([rms(e), rms(e[1]-e[0]), rms(e[:,1]-e[:,0]),
                       np.sqrt(4*rms(np.concatenate(shifts))**2 + rms(np.stack(stripes))**2
                               + rms(stripes[1]-stripes[0])**2),
                       rms(np.concatenate(residuals))])
    return values,errors


def record(label, family, ok, **info):
    cases.append(dict(name=label,family=family,**{'pass':bool(ok)},**info))


def main():
    def stop(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise TimeoutError("verification timeout")
    signal.signal(signal.SIGTERM,stop)
    start = time.monotonic()
    sampler = Sampler()
    scores = []
    proc = subprocess.Popen([sys.executable,'-IB','worker.py'],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL, user=65534, group=65534,
        extra_groups=[],start_new_session=True)
    threading.Thread(target=monitor,args=(proc,),daemon=True).start()
    failure = None
    try:
        for i in range(len(families)*repeats):
            family = families[i//repeats]
            if failure is None:
                try:
                    values,errors = trial(i,proc,sampler)
                    scores.append(values)
                    record(i,family,max(errors)<=1e-7,
                           metrics=dict(zip(names,values.tolist())),operators=errors.tolist())
                    continue
                except Exception as exc:
                    failure = type(exc).__name__+' '+str(exc)[:120]
            record(i,family,False,error=failure)
        if not failure:
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait()!=0:
                failure = 'invalid worker exit'
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    record('worker','execution',failure is None and peak<=3*1024**3,peak_bytes=peak,error=failure)
    for j,family in enumerate((*families,'pooled')):
        subset = scores if family=='pooled' else scores[j*repeats:(j+1)*repeats]
        limits = pooled if family=='pooled' else regional
        complete = len(subset)==(len(families)*repeats if family=='pooled' else repeats)
        aggregate = np.mean if family=='pooled' else np.max
        axis_values = aggregate(subset,axis=0) if complete else [None]*len(names)
        for key,val,limit in zip(names,axis_values,limits):
            record(key,family,val is not None and val<=limit,value=val,limit=limit)
    passed = sum(c['pass'] for c in cases)
    summary = {}
    for family in (*families,'pooled','execution'):
        group = [c['pass'] for c in cases if c['family']==family]
        summary[family] = {'total':len(group),'pass':sum(group),'fail':group.count(False)}
    result = {'counts':{'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              'families':summary,'cases':cases,'seconds':time.monotonic()-start}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if passed==len(cases):
        (out/'reward.txt').write_text('1.0\n')


if __name__=='__main__':
    main()
