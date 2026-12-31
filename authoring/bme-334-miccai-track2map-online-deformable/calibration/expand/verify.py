import sys, shutil, subprocess, time, tempfile, hashlib, resource
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, '/tests')
from phantom import episode, CASES, project

SEED = 85127
REPEATS = 16
LIMIT = np.array([.098,.076,.145,.184,.01415])
WORST = np.array([.121,.093,.172,.220,.016])
FIXED = {'pose_utils.py': 'bf2d9d7a490f871e504821c47718ccba913481529ec0e238732ab5d27c0dff28', 'operators.py': 'b236e5a9caaa4e79c2561b87fb9ca148f013d8a8ed708a845b5aea8a19311753', 'session.py': 'c566732a27ea3c0f9872b98c889fb61f5381ab83759fa8247780afe12707c217'}
ROOT = Path('/workspace')


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def suite(child):
    def send(*parts):
        for a in parts:
            child.stdin.write(np.asarray(a, dtype='<f8').tobytes())
        child.stdin.flush()
    rows = []
    bounds = np.full(6, -np.inf)
    for case in range(len(CASES)):
        err = np.zeros(5)
        count = np.zeros(5)
        for repeat in range(REPEATS,24):
            rest, shape, K, frames = episode(case, [SEED,case,repeat])
            send(shape, rest, K)
            index = np.arange(len(rest)).reshape(shape)
            ids = index[::2,::2].ravel()
            field = SparseMap(rest, ids)
            tl,tr,bl,br = (a.ravel() for a in (index[:-1,:-1],index[:-1,1:],index[1:,:-1],index[1:,1:]))
            a,b = np.r_[tl,tl],np.r_[tr,bl]
            a,b = np.r_[a,index[-1,:-1],index[:-1,-1]],np.r_[b,index[-1,1:],index[1:,-1]]
            def lengths(p):
                return np.linalg.norm(p[b]-p[a],axis=1)
            L = lengths(rest)
            T = np.eye(4)
            for tracks, prior, truth, actual, uv in frames:
                send(0,tracks) if prior is None else send(1,prior,tracks)
                size = 6+ids.size*3
                raw = np.frombuffer(child.stdout.read(8*size),dtype='<f8').copy()
                check(len(raw)==size and np.isfinite(raw).all(), 'missing or invalid prediction')
                magnitudes = [np.linalg.norm(raw[:3]), np.linalg.norm(raw[3:6]), np.abs(raw[6:]).max()]
                bounds[:3] = np.maximum(bounds[:3], magnitudes)
                check(np.all(bounds[:3] <= [.25,12,18]),'increment/control bound')
                T = compose(T,raw[:6])
                p = field.read(raw[6:].reshape(-1,3))
                pred,z = project(p,T,K)
                bounds[3:5] = np.maximum(bounds[3:5], [-z.min(),z.max()])
                check(z.min()>=20 and z.max()<=120,'invalid depth')
                for i,j,k in ((tl,tr,bl),(br,bl,tr)):
                    d,e = p[j]-p[i],p[k]-p[i]
                    area = d[:,0]*e[:,1]-d[:,1]*e[:,0]
                    check(area.min()>0,'fold')
                    bounds[5] = max(bounds[5],-area.min())
                missing = tracks[:,3]==0
                for m,res in enumerate((T[:3,3][None]-truth[:3,3],
                    Rotation.from_matrix(T[:3,:3]@truth[:3,:3].T).as_rotvec(degrees=True)[None],
                    p-actual, pred[missing]-uv[missing], (lengths(p)-lengths(actual))/L)):
                    err[m] += np.sum(res**2)
                    count[m] += len(res)
            send(-1)
        row = np.sqrt(err/count)
        rows.append(row)
        print(case, *row, flush=True)
    print('physical extrema', *(bounds * [1,1,1,-1,1,-1]))
    return np.array(rows)


def run():
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name in [*FIXED,'run.py','deformation.py']:
            data = (ROOT/name).read_bytes()
            if name in FIXED:
                check(hashlib.sha256(data).hexdigest()==FIXED[name], 'immutable file changed')
            (path/name).write_bytes(data)
        shutil.copyfile('worker.py', path/'worker.py')
        sys.path.insert(0, tmp)
        global SparseMap, compose
        from operators import SparseMap, compose
        for f in path.iterdir():
            f.chmod(0o444)
        path.chmod(0o755)
        with subprocess.Popen([sys.executable,'-B','worker.py'], cwd=tmp, user=65534,
                group=65534, extra_groups=[], stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                env=dict(PATH='/usr/bin:/bin', HOME='/tmp', PYTHONHASHSEED='0',
                         OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                         TORCH_NUM_THREADS='1')) as child:
            try:
                rows = suite(child)
                child.stdin.close()
                check(child.wait(timeout=8)==0,'worker failed')
            finally:
                child.kill()
    pooled = np.sqrt(np.mean(rows**2,axis=0))
    worst = rows.max(0)
    print('pooled',*pooled,'worst',*worst)
    print('elapsed',time.monotonic()-start,'peak KiB parent/worker',
          *[resource.getrusage(i).ru_maxrss for i in (0,-1)])
    if np.any(pooled>LIMIT) or np.any(worst>WORST) or not np.isfinite(rows).all():
        raise SystemExit('metric limit exceeded')


if __name__=='__main__':
    run()
