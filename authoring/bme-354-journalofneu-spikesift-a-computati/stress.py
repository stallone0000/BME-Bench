import sys, time, subprocess, shutil, tempfile, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path[:0] = ['/tests','/opt']
from phantom import REGIMES, synthesize
from score import counts, metrics
from arraycore.pipeline import validate

POOLED = np.array([.171,.030,.207,.626,.130])
CEILING = np.array([.246,.0375,.278,.872,.139])
SEED = 83014726

def prefetch(stream, pool):
    # Only one generator advance at a time. The next acquisition can be
    # synthesized while the worker sorts the previous one.
    current = next(stream)
    while current is not None:
        following = pool.submit(next, stream, None)
        yield current
        current = following.result()


def grade(seed):
    start=time.monotonic()
    digest=hashlib.sha256()
    rows=[]
    with tempfile.TemporaryDirectory() as folder:
        package=shutil.copytree('/opt/arraycore',Path(folder)/'arraycore')
        for module in ['_core.py','registration.py']:
            src=Path('/workspace/arraycore')/module
            if src.is_symlink() or src.read_bytes()==(package/module).read_bytes():
                print('missing integration',module)
                return False
            shutil.copyfile(src,package/module)
        with ThreadPoolExecutor(max_workers=1) as pool, subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py'],
                              cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            try:
                for i in range(len(REGIMES)):
                    totals=np.zeros(8)
                    for x,w,sites,d,truth in prefetch(synthesize(seed,i),pool):
                        proc.stdin.write(x.tobytes()+w.tobytes())
                        proc.stdin.flush()
                        header=proc.stdout.read(16)
                        delta,size=np.frombuffer(header,float)
                        if not (-30<=delta<=30 and 0<=size<=5320 and size==int(size)):
                            raise ValueError('bad header')
                        raw=proc.stdout.read(int(size)*24)
                        digest.update(header+raw)
                        events=np.frombuffer(raw,float).reshape(int(size),3)
                        validate(events,len(x),len(w))
                        totals+=counts(d,truth,delta,events)
                    rows.append(totals)
                    print('regime',i,metrics(totals),flush=True)
            finally:
                proc.kill()
    pooled=metrics(np.sum(rows,axis=0))
    worst=np.max([metrics(v) for v in rows],axis=0)
    ok=bool((pooled<=POOLED).all() and (worst<=CEILING).all())
    print(json.dumps(dict(counts=np.array(rows).tolist(),pooled=pooled.tolist(),
                          worst=worst.tolist(),passed=ok,digest=digest.hexdigest(),
                          seconds=round(time.monotonic()-start,3))))
    return ok

if __name__=='__main__':
    raise SystemExit(0 if grade(SEED) else 1)
