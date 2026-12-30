import sys, subprocess, json, hashlib, time, resource
sys.path[:0]=['/opt/reader','/tests']
from phantom import case, REGIMES
from measure import evaluate
import numpy as np
from reader import extract
from relation import RelationExtractor
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
LIMITS=np.array([.000930,.001525,.01062,.00597,1.105])
CAPS=np.array([.001005,.001625,.01295,.00860,1.200])
SEED=1162310862
REPS=12


def run(seed=SEED,reps=REPS):
    start=time.monotonic()
    model=RelationExtractor()
    batch=[]
    digest=hashlib.sha256()
    proc=subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,cwd='/workspace')
    try:
        for r in range(len(REGIMES)):
            scores=[]
            for k in range(reps):
                doc=extract(case(seed,r,k),model)
                proc.stdin.write(json.dumps(doc)+'\n')
                proc.stdin.flush()
                data=proc.stdout.readline(100000)
                if not data or not data.endswith('\n'):
                    raise ValueError('missing or oversized output')
                digest.update(data.encode("utf-8"))
                scores.append(evaluate(doc,json.loads(data)))
            batch.append(np.mean(scores,axis=0))
            print(r,' '.join('%.9f'%x for x in batch[-1]),flush=True)
        proc.stdin.close()
        if proc.wait(timeout=10)!=0:
            raise ValueError('worker exit')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    print("output digest",digest.hexdigest())
    pooled=np.mean(batch,axis=0)
    print('pooled',' '.join('%.10f'%x for x in pooled))
    print('failed regimes',np.count_nonzero(np.any(batch>CAPS,axis=1)),
          'per metric',np.count_nonzero(batch>CAPS,axis=0))
    print('elapsed',time.monotonic()-start,'rss KiB',*[resource.getrusage(i).ru_maxrss for i in (0,-1)])
    return bool(np.all(pooled<=LIMITS) and np.all(batch<=CAPS))


if __name__=='__main__':
    sys.exit(0 if run() else 1)
