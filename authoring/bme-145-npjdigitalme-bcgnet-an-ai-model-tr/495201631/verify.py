import hashlib
import json
import sys
import types
import time
import subprocess
from pathlib import Path
from contextlib import ExitStack
import numpy as np

SEED = 495201631
N = 300
COUNT = 18
POOL = np.array([0.0361, 0.0546, 0.00922, 0.00434, 0.0177, 0.0325])
WORST = np.array([0.0572, 0.127, 0.0144, 0.00547, 0.0219, 0.0731])


def frozen():
    # Import only checksummed code in the grader, with both edit regions excised.
    sources = {}
    for name, (fixed, original) in json.loads(Path('/tests/sealed.json').read_text()).items():
        data = Path(name).read_bytes()
        if name in ('model.py','extractors.py'):
            if hashlib.sha256(data).hexdigest()==original:
                raise ValueError('unimplemented module '+name)
            left,middle = data.split(b'        # BEGIN EDIT\n')
            _,right = middle.split(b'        # END EDIT')
            data = left+b'        pass\n'+right
        if hashlib.sha256(data).hexdigest()!=fixed:
            raise ValueError('protected region '+name)
        sources[name]=data
    for key in ['residual','heads','model','extractors','pipeline']:
        mod = sys.modules[key] = types.ModuleType(key)
        exec(compile(sources[key+'.py'],key+'.py','exec'),mod.__dict__)
    return mod


def process(stack, mode):
    cmd = [sys.executable, '-IB', '-c',
           'import sys;sys.path.insert(0,"/workspace");from pipeline import run_worker;run_worker(sys.argv[1])', mode]
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    stack.enter_context(proc)
    stack.callback(proc.kill)
    def call(args, rates):
        proc.stdin.write(N.to_bytes(4,'little'))
        for a in args:
            proc.stdin.write(a.astype('<f4',copy=False).tobytes())
        proc.stdin.flush()
        x = np.frombuffer(proc.stdout.read(4*N*sum(rates)),'<f4')
        if len(x)!=N*sum(rates) or not np.isfinite(x).all():
            raise ValueError('stream failure')
        return tuple(np.split(x,N*np.cumsum(rates[:-1])))
    return call


def main():
    start = time.monotonic()
    pipe = frozen()
    import torch
    torch.set_num_threads(1)
    sys.path.append('/tests')
    from phantom import case, PROFILES
    net = pipe.monitor()
    scores = []
    clean_disagreement = []
    with ExitStack() as stack, torch.inference_mode():
        force = process(stack,'force')
        transfer = process(stack,'transfer')
        for i in range(len(PROFILES)):
            records = []
            for j in range(COUNT):
                obs, target, labels = case(SEED,i,j,N)
                side = force(tuple(obs.values()),(2,50,400))
                main_pair = transfer(side[:2],(4,4))
                streams = dict(zip(pipe.RATES, main_pair+side))
                for v,(lo,hi) in zip(streams.values(),[(30,180),(-5,5),(-5,5),(-3,3),(-3,3)]):
                    if v.min()<lo or v.max()>hi:
                        raise ValueError('physical bounds')
                inputs = [pipe.tokens(s,N) for s in (target,streams)]
                ref, pred = net(**{k:torch.stack([d[k] for d in inputs]) for k in pipe.RATES}).numpy()
                clean_disagreement.append(np.mean((ref>.5)!=labels))
                def rmse(x,y,r):
                    return np.sqrt(np.mean((x.astype(float)-y)[10*r:-10*r]**2))
                errors = [rmse(streams[k],target[k],r) for k,r in pipe.RATES.items()]
                records.append(errors+[rmse(pred,ref,1)])
            scores.append(np.mean(records,axis=0))
            print('group',i+1,*['%.8f'%x for x in scores[-1]],flush=True)
    scores=np.array(scores)
    avg = scores.mean(0)
    worst = scores.max(0)
    print('pool',*['%.9f'%x for x in avg])
    print('worst',*['%.9f'%x for x in worst])
    print('failed',int(np.sum((scores>WORST).sum(axis=1)>=2)), 'groups on two or more axes')
    print('clean disagreement',np.mean(clean_disagreement),'elapsed',round(time.monotonic()-start,2))
    if not (np.all(avg<=POOL) and np.all(worst<=WORST)):
        raise SystemExit(1)


if __name__=='__main__':
    main()
