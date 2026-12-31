import hashlib
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from phantom import N,T,PROFILES,anatomy,subject,calibration,rollout

root = Path('/workspace')
here = Path(__file__).parent
# Pin the original data path, while leaving both update methods open.
CHECKS = {'cost_funcs': ('', '7aa3f40688881a45ac3539b9401c1a70d341307c39f382bdc1271021590ee7ec'), 'fl_sim_client': ('    def train_model(self):', 'ac39b31ec86d69893597c96d33439f8810ccf5dc89edd1122cdfab64c1edc4ea'), 'fl_sim_server': ('    def agg_local_weights(self):', 'de4a0d594c5a7e1a474e5a0e6ad04451898589a29b61243803ba8168b3e81923')}
for name,(marker,digest) in CHECKS.items():
    data = (root/(name+'.py')).read_bytes()
    if marker:
        data = data[:data.index(marker.encode())+len(marker)]
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError("fixed source changed: "+name)
sys.path.append(str(root))
from cost_funcs import cost_l2

METRICS = ['cold','personal','tracking','roughness','tail','spread']
LIMITS = np.array([7.98, 3.39, 4.48, 0.307, 8.62, 0.254])
WORST = np.array([8.92, 4.20, 4.73, 0.360, 11.05, 0.329])


def simulate(workers, rng, p):
    common = anatomy(rng)
    donors = subject(rng,common,p)
    users = subject(rng,common,p)

    def send(worker,*args):
        for a in args:
            worker.stdin.write(a.astype('<f8',copy=False).tobytes())
        worker.stdin.flush()

    def get(worker):
        w = np.frombuffer(worker.stdout.read(1024),'<f8').reshape(2,64)
        if not np.isfinite(w).all() or not 1e-8 <= np.linalg.norm(w) <= 40:
            raise ValueError('invalid decoder')
        return w


    def train(group, prior, start):
        batch = calibration(rng,group,p,start>0)
        for i in range(N):
            send(workers[start+i],*(a[i] for a in batch),prior)
        return np.stack([get(workers[start+i]) for i in range(N)])

    uploads = train(donors,np.zeros((2,64)),0)
    send(workers[-1],uploads)
    global_w = get(workers[-1])
    local = train(users,global_w,N)
    v,intent,pos,r,signals = rollout(rng,users,p,global_w,local)
    losses = [[cost_l2(x.T,d,label.T,alphaD=0,alphaE=1)
               for x,d,label in zip(signals[k],models,intent[k])]
              for k,models in enumerate((np.broadcast_to(global_w,local.shape),local))]
    velocity = np.sqrt(np.mean(losses,axis=1)/T)
    err = np.linalg.norm(v-intent[:,:,1:],axis=-1)
    tracking = np.linalg.norm(r-pos[1,:,:-1],axis=-1)
    dv = np.linalg.norm(np.diff(v[1],axis=1),axis=-1)
    unit = uploads / np.linalg.norm(uploads,axis=(1,2),keepdims=True)
    spread = np.linalg.norm(unit-unit.mean(0))/np.sqrt(N)
    rms = lambda x: np.sqrt(np.mean(x*x))
    peak = np.max(np.linalg.norm(v,axis=-1))
    bounds = np.max(np.abs(pos)/[36,24])
    return np.array([velocity[0],velocity[1],rms(tracking),rms(dv),
                     np.quantile(err[1],.99),spread]), np.array([peak,bounds])


def evaluate(seed, reps):
    start = time.monotonic()
    workers = []
    try:
        for j in range(2*N+1):
            role = 'server' if j==2*N else 'client'
            workers.append(subprocess.Popen([sys.executable,'-IB',str(here/'worker.py'),role],
                                             stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        results = []
        worst = np.zeros(2)
        for i,p in enumerate(PROFILES):
            scores = []
            for j in range(reps):
                score,safety = simulate(workers,np.random.default_rng([seed,i,j]),p)
                scores.append(score)
                worst = np.maximum(worst,safety)
            row = np.mean(scores,axis=0)
            results.append(row)
            print(i, *row.round(6), 'miss', ','.join(np.array(METRICS)[row>WORST]),flush=True)
        pooled = np.mean(results,axis=0)
        print('pooled', *pooled.round(7))
        print('worst', *np.max(results,axis=0).round(7))
        print('safety', *worst.round(6))
        ok = (pooled<=LIMITS).all() and (np.max(results,axis=0)<=WORST).all() and (worst<=[26,1]).all()
        return ok
    finally:
        for w in workers:
            w.terminate()
            w.wait()
        print('seconds', round(time.monotonic()-start,2))
        peak = Path('/sys/fs/cgroup/memory.peak')
        if peak.exists():
            print('peak bytes',peak.read_text().strip())

if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv)>1 else 371
    sys.exit(0 if evaluate(seed,4) else 1)
