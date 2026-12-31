import ast
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

root = Path('/workspace')
test = Path(__file__).parent
sys.path.insert(0,str(test))
sys.path.append(str(root))
if hashlib.sha256((root/'instrument.py').read_bytes()).hexdigest() != 'f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a':
    raise ValueError('instrument changed')
from phantom import generate, N, M, S, T, families
from score import metrics

pool = np.array([.250,.192,.0205,.126,.081])
cap = np.array([.294,.230,.0283,.155,.095])


def scaffold():
    # Discard both bodies before running the unmodified cascade in the parent.
    tree = ast.parse((root/'model.py').read_text())
    for cls in tree.body:
        if isinstance(cls,ast.ClassDef):
            for node in cls.body:
                if isinstance(node,ast.FunctionDef) and node.name in ('restore','calibrate'):
                    node.body = [ast.Pass()]
    if hashlib.sha256(ast.dump(tree).encode()).hexdigest() != '7c9392c0a789829b20642e01074d83e755eb1cbb33f0c20e5dbf4d75617d68e1':
        raise ValueError('change only the two method bodies')
    scope = {}
    exec(compile(ast.fix_missing_locations(tree),'cascade','exec'),scope)
    return scope['Reconstruction']()


def invoke(proc, shape, limit, *args):
    buf = io.BytesIO()
    np.savez(buf,*args)
    size = buf.tell()
    proc.stdin.write(size.to_bytes(8,'little'))
    proc.stdin.write(buf.getbuffer())
    proc.stdin.flush()
    data = proc.stdout.read(8*int(np.prod(shape)))
    if len(data) != 8*int(np.prod(shape)):
        raise ValueError("reconstruction stage failed before a complete array was returned")
    a = np.frombuffer(data,dtype='<f8').copy().reshape(shape)
    if not np.isfinite(a).all() or abs(a).max()>limit:
        raise ValueError("nonfinite or unsafe amplitude")
    return a


def run(seed):
    start = time.monotonic()
    model = scaffold()
    workers = []
    results = []
    digest = hashlib.sha256()
    try:
        for role in ('restore','calibrate'):
            workers.append(subprocess.Popen([sys.executable,'-I','-B',str(test/'worker.py'),role],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=root))
        model.encoder.restore = lambda *a: invoke(workers[0],(N,S,T),2,*a)
        model.decoder.calibrate = lambda *a: invoke(workers[1],(N-M,S),4,*a)
        for i in range(len(families)):
            rows = []
            for j in range(10):
                data,truth = generate(seed,i,j)
                a,b,v = model(**data)
                if not np.isfinite(v).all() or np.any(v[:,~data['mask']]):
                    raise ValueError("invalid volume")
                for item in (a,b,v):
                    digest.update(item.tobytes())
                rows.append(metrics(truth,(a[M:],b,v),data['mask']))
            results.append(np.mean(rows,axis=0))
            print('group',i,*results[-1],flush=True)
    finally:
        for worker in workers:
            worker.kill()
            worker.wait()
    avg = np.mean(results,axis=0)
    worst = np.max(results,axis=0)
    print('mean',*avg)
    print('peak',*worst)
    print('digest',digest.hexdigest())
    print('seconds',time.monotonic()-start)
    print('memory_bytes',Path('/sys/fs/cgroup/memory.peak').read_text().strip()
          if Path('/sys/fs/cgroup/memory.peak').exists() else 'unknown')
    return bool(np.all(avg<=pool) and np.all(worst<=cap))


if __name__ == '__main__':
    sys.exit(0 if run(2207899196) else 1)
