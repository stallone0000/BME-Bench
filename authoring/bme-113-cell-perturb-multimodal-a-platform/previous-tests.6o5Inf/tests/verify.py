import io
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fields import field, CASES
from score import evaluate

FIXED = {'__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'kernels.py': '61d0bce619be8e036dbf6859401a793a89fcb587d852aa73933d1e23bf99a275', 'tile.py': 'e561ceee5164fa256c82f6887f85500db83fc058e5a9bd8863e7a3946e6f8f8d'}
POOL = np.array([.037,.152,.0295,.203,.144,.183])
SINGLE = np.array([.046,.185,.049,.235,.170,.220])


def send(p,*args):
    for arg in args:
        buf = io.BytesIO()
        np.save(buf,np.asarray(arg),allow_pickle=False)
        p.stdin.write(struct.pack("<I",buf.tell()))
        p.stdin.write(buf.getbuffer())
    p.stdin.flush()


def receive(p,limit,shape):
    n, = struct.unpack('<I',p.stdout.read(4))
    if not 1 <= n <= limit:
        raise ValueError("length")
    return np.frombuffer(p.stdout.read(8*n*int(np.prod(shape))),'<f8').reshape(n,*shape)


def stage(root):
    pkg = root/'processing'
    pkg.mkdir()
    for name in [*FIXED,'registration.py','spot_decoding.py']:
        path = Path('/workspace/processing')/name
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 2**20:
            raise ValueError(name)
        data = path.read_bytes()
        if name in FIXED and hashlib.sha256(data).hexdigest()!=FIXED[name]:
            raise ValueError("modified fixed file "+name)
        (pkg/name).write_bytes(data)
    root.chmod(0o755)
    sys.path.insert(0,str(root))


def judge(root):
    stage(root)
    from processing.tile import initial,geometry,apply_shifts_by_image_index,export
    scores = []
    env = dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/nonexistent',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with subprocess.Popen([sys.executable,'-IB','-c',(HERE/'worker.py').read_text()],
                          cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          user=65534,group=65534,extra_groups=(),start_new_session=True) as p:
        try:
            for i in range(len(CASES)):
                inputs,truth = field(i)
                raw,fid,codes,n,psf,gains,mix,noise,mask = inputs
                coarse = initial(fid)
                p.stdin.write(b'+')
                send(p,fid,coarse)
                flow = geometry(fid,coarse,receive(p,7,(2,3)))
                stack = apply_shifts_by_image_index(raw,flow)
                send(p,stack,codes,n,psf,gains,mix,noise,mask)
                rows = receive(p,4096,(24,))
                out = export(rows,codes,n,mask)
                scores.append(evaluate(flow,out,truth))
            p.stdin.close()
            if p.wait(timeout=10):
                raise ValueError("worker exit")
        finally:
            if p.poll() is None:
                p.kill()
    s = np.array(scores)
    means = s.mean(0)
    print(json.dumps(dict(cases=s.tolist(),pooled=means.tolist(),
                          worst=s.max(0).tolist(),failed=(s>SINGLE).sum(1).tolist())))
    return np.all(s<=SINGLE) and np.all(means<=POOL)


if __name__=='__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        passed = judge(Path(tmp))
    print("elapsed",round(time.monotonic()-start,3),flush=True)
    sys.exit(0 if passed else 1)
