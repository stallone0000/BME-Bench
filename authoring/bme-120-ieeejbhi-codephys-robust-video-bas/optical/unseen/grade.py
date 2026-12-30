import os, sys, json, subprocess, signal, time, threading
from pathlib import Path
import numpy as np
import torch
root = Path(__file__).parent
sys.path[:0] = [str(root/'fixed'),str(root)]
import bench
from metrics import names,pool,group,peak,errors
from phantom import profiles,make

def protected(name,path):
    b = (path/name).read_bytes()
    if name in ('pulse.py','spatial.py'):
        start = b'        # BEGIN SUBMISSION\n'
        end = b'        # END SUBMISSION\n'
        if b.count(start)!=1 or b.count(end)!=1:
            raise ValueError(name)
        a,body = b.split(start)
        body,z = body.split(end)
        if not body.endswith(b'\n'):
            raise ValueError(name)
        b = a+start+end+z
    return b

def monitor(proc):
    global rss,reason
    while proc.poll() is None:
        total = 0
        for f in Path('/proc').glob('[0-9]*/status'):
            try:
                lines = f.read_text().splitlines()
                if any(s.startswith('Uid:') and s.split()[1]=='65534' for s in lines):
                    total += sum(int(s.split()[1]) for s in lines if s.startswith('VmRSS:'))
            except (OSError,ValueError):
                pass
        rss = max(rss,total)
        if total>3*1024**2 or time.monotonic()-start>500:
            reason = 'memory' if total>3*1024**2 else 'timeout'
            proc.kill()
            break
        time.sleep(.05)

def grade():
    global start
    for name in ['bench.py','pulse.py','spatial.py','calibration.npy']:
        if protected(name,Path('/workspace'))!=protected(name,root/'fixed'):
            raise ValueError('protected '+name)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    front,codec = bench.WeightMapGenerator().eval(),bench.instrument()
    C = codec.codebook.weight.double().numpy()
    read = lambda x: bench.read_signal(codec,x)
    clips = [(k,n,*make(k,n,read)) for k in profiles for n in range(3)]
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable,'-IB',sys.argv[1]],cwd='/workspace',
        user=65534,group=65534,extra_groups=[],start_new_session=True,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        env=dict(PATH=os.environ['PATH'],HOME='/tmp',OMP_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
    threading.Thread(target=monitor,args=(proc,),daemon=True).start()
    try:
        for k,n,args,p,j,G in clips:
            proc.stdin.write(b''.join(a.tobytes() for a in args))
            proc.stdin.flush()
            data = np.frombuffer(proc.stdout.read(428*8),'d')
            if data.size!=428 or not np.isfinite(data).all():
                raise ValueError('invalid worker response')
            ref = args[1]
            g = bench.read_map(front,data[:64].reshape(8,8).copy(),ref)
            if not np.array_equal(g.ravel(),data[64:128]):
                raise ValueError('readout mismatch')
            y,i = read(data[128:])
            z = errors(p,y,j,i,C,(g-G)[~ref])
            if not np.isfinite(z).all():
                raise ValueError('nonfinite score')
            scores.append(z)
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait(timeout=5):
            raise ValueError('worker exit')
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()

rss,start,reason,scores = 0,time.monotonic(),'',[]
try:
    grade()
except Exception as ex:
    reason = reason or (type(ex).__name__+' '+str(ex)[:120])
cases,families = [],{}
for idx,k in enumerate(profiles):
    chunk = scores[3*idx:3*idx+3]
    mean = np.mean(chunk,axis=0)[:5] if len(chunk)==3 else None
    good = bool(mean is not None and (mean<=group).all())
    families[k] = dict(mean=None if mean is None else mean.tolist(),pass_mean=good)
    for n in range(3):
        z = chunk[n] if n<len(chunk) else None
        cases.append(dict(family=k,index=n,metrics=None if z is None else z.tolist(),
            passed=bool(good and (z[5:]<=peak).all())))
pooled = np.mean(scores,axis=0)[:5] if len(scores)==36 else None
ok = bool(not reason and pooled is not None and (pooled<=pool).all())
passed = sum(c['passed'] for c in cases)
out = dict(counts={'total':36,'pass':passed,'fail':36-passed},families=families,cases=cases,
    metrics=names,pooled=None if pooled is None else pooled.tolist(),global_pass=ok,
    worker_error=reason,worker_sec=time.monotonic()-start,rss_kib=rss)
log = Path('/logs/verifier')
(log/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
(log/'reward.txt').write_text('1.0\n' if ok and passed==36 else '0.0\n')
