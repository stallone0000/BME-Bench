import sys
import time
import numpy as np
import subprocess
from pathlib import Path
import hashlib
from contextlib import ExitStack
from phantom import session, PROFILES

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
SEED = 71044693
LIMITS = np.array([0.320, 0.285, 0.0133, 0.238, 0.1225, 0.0280])
CAPS = np.array([0.350, 0.313, 0.0179, 0.272, 0.151, 0.0340])


def integrity():
    for row in (HERE/'pins').read_text().splitlines():
        digest, name = row.split()
        data = (ROOT/name).read_bytes()
        if name in ('core/encoder.py', 'core/probe.py'):
            data, sep, tail = data.partition(b'# EDIT BELOW\n')
            assert sep and tail.strip()
            assert hashlib.sha256(tail).hexdigest() not in (HERE/'starters').read_text(), 'starter unchanged'
        assert hashlib.sha256(data).hexdigest() == digest, name


def feed(proc, data):
    proc.stdin.write(data.astype('<f8').tobytes())


def stream(proc, arrays, channels):
    result = []
    for frames in zip(*(x.swapaxes(0,1) for x in arrays)):
        for frame in frames:
            feed(proc, frame)
        proc.stdin.flush()
        y = np.frombuffer(proc.stdout.read(48*channels), dtype='<f8').reshape(6, channels)
        assert np.isfinite(y).all() and np.max(abs(y)) <= (6 if channels==96 else 5)
        result.append(y)
    return np.stack(result,1)


def metrics(truth, obs, target, x, y, a, b):
    from core.probe import r2_axes
    mask = np.isnan(obs)
    rms = lambda q: np.sqrt(np.mean(q*q))
    hold = np.linalg.norm(target, axis=-1) <= .75
    angle = 1 - np.mean((a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)))
    err = y-target
    loss = 1.-np.mean(r2_axes(y.reshape(-1,2),target.reshape(-1,2)))
    return np.array([rms((x-truth)[mask]), rms((x-truth)[~mask]), angle,
                     np.sqrt(loss), rms(err[hold]), rms(np.diff(err,axis=1))])


def main():
    start = time.monotonic()
    integrity()
    import types
    # Load only pinned code in the scorer. Submitted tails run in workers.
    for name in ('core','core.layers','core.encoder','core.probe'):
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        mod.__package__ = 'core'
        if name=='core':
            mod.__path__ = []
            continue
        path = ROOT/(name.replace('.','/')+'.py')
        mod.__file__ = str(path)
        exec(compile(path.read_bytes().partition(b'# EDIT BELOW\n')[0],str(path),'exec'),mod.__dict__)
    import torch
    from core.encoder import Encoder
    torch.set_num_threads(2)
    torch.manual_seed(0)
    net = Encoder.load()
    with ExitStack() as stack:
        def launch(mode):
            p = stack.enter_context(subprocess.Popen(
                [sys.executable,'-I','-B',str(HERE/'worker.py'),mode],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            stack.callback(p.kill)
            return p
        rec, dec = launch('restore'), launch('decode')
        values = []
        for i, profile in enumerate(PROFILES):
            cal, vel, obs, clean, actual = session(SEED,i)
            feed(rec,cal)
            feed(dec,cal)
            feed(dec,vel)
            x = stream(rec,[obs],96)
            subset = np.random.default_rng([i,SEED,72]).choice(6, 2, replace=False)
            z = net.embed(x[subset])
            y = stream(dec,[x],2)
            score = metrics(clean,obs,actual,x,y,net.embed(clean[subset]),z)
            values.append(score)
            print(profile[-1], *score, 'elapsed',round(time.monotonic()-start,2),flush=True)
        for p in (rec,dec):
            p.stdin.close()
            assert p.wait()==0
    mean = np.mean(values, axis=0)
    print('mean',*mean)
    print('max',*np.max(values,axis=0))
    print('failed by regime',np.sum(values>CAPS,axis=1))
    assert np.all(mean<=LIMITS) and np.all(values<=CAPS), 'limits'


if __name__=='__main__':
    main()
