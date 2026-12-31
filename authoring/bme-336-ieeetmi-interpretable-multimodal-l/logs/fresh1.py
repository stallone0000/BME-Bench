from pathlib import Path
import sys, subprocess, hashlib, tempfile, json, time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace')
sys.path.insert(0,str(HERE))
assert hashlib.sha256((ROOT/'operators.py').read_bytes()).hexdigest()=='1fb8f2ecc07d8660851f01bff4a0bf7bc2362f06152946246b06864c1b21e572'
sys.path.append(str(ROOT))
from grade import errors
from phantom import suite,COUNT

KEY=815969
POOL=np.array([.108,.00945,.017,.00695,.294])
WORST=np.array([.163,.01170,.02065,.00810,.332])

def verify():
    metrics=[]
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        proc=subprocess.Popen([sys.executable,'-I','-B',str(HERE/'worker.py'),tmp],
                              cwd=ROOT, stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            for f,(data,label) in suite(KEY):
                np.savez(path/'input.npz',**data)
                proc.stdin.write('go\n')
                proc.stdin.flush()
                assert proc.stdout.readline()=='complete\n'
                ans=path/'answer.bin'
                n=160+20*48*48
                assert ans.stat().st_size==n*8
                vals=np.fromfile(ans,dtype='<f8',count=n)
                ans.unlink()
                metrics.append(errors(data,label,vals[:160].reshape(2,2,10,4),
                                      vals[160:].reshape(2,10,48,48)))
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)
    families=np.array(metrics).reshape(10,COUNT,5).mean(1)
    pool=families.mean(0)
    ok=bool((pool<=POOL).all() and (families<=WORST).all())
    print(json.dumps(dict(regimes=families.tolist(),mean=pool.tolist(),
                          elapsed=time.monotonic()-start,passed=ok)),flush=True)
    return ok

if __name__=='__main__':
    sys.exit(0 if verify() else 1)
