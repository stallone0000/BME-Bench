import os, sys, signal, json, time, resource, stat
from pathlib import Path
from multiprocessing import Pipe
start = time.monotonic()
stage = Path(sys.argv[1])
sys.path.insert(0, '/tests')
import scipy.signal, scipy.optimize
import torch
import numpy as np
from phantom import groups, session

torch.set_num_threads(1)
axes = ['R','RR','T','Wave','Cycle','Peak']
limits = {}
for line in Path('/tests/CONTRACT.md').read_text().splitlines():
    if line.startswith('| ') and line.count('|') == 8:
        name,*values = map(str.strip,line.strip('|').split('|'))
        if name != 'Regime':
            limits[name] = list(map(float,values))
assert len(limits)==13
cases = []


def stage_sources():
    target = stage/'nets'
    target.mkdir()
    for src in Path('/tests/nets').glob('*.py'):
        path = Path('/workspace/nets')/src.name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 2**20:
            raise ValueError(src.name)
        ref, got = src.read_bytes(), path.read_bytes()
        marker = b'# EDIT BELOW\n'
        if not (got.startswith(ref.split(marker)[0]+marker) if marker in ref else got == ref):
            raise ValueError(src.name)
        (target/src.name).write_bytes(got)
        (target/src.name).chmod(0o444)
    target.chmod(0o555)
    stage.chmod(0o555)


def candidate(conn):
    os.chdir(stage)
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    sys.path[0] = str(stage)
    with open(os.devnull,'w') as null:
        os.dup2(null.fileno(),1)
        os.dup2(null.fileno(),2)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    decoder, estimator = CNNLSTMDecoder().eval(), ECGParameterEstimator().eval()
    with torch.no_grad():
        for _ in range(4):
            inputs = conn.recv()
            y = estimator(decoder(*inputs))
            if type(y) is not np.ndarray or y.shape != (12,3) or y.dtype != np.float64:
                raise ValueError('interface')
            conn.send_bytes(y.tobytes())


def evaluate(i):
    parent,child = Pipe()
    pid = os.fork()
    if not pid:
        parent.close()
        send.close()
        receive.close()
        try:
            candidate(child)
        except BaseException as err:
            try:
                child.send_bytes(type(err).__name__.encode()[:80])
            finally:
                os._exit(1)
        os._exit(0)
    child.close()
    rows = []
    offset = 0
    finished = False
    try:
        for args,truth in session(i):
            parent.send(args)
            buf = parent.recv_bytes(288)
            if len(buf)!=288:
                raise ValueError(buf.decode(errors='replace'))
            y = np.frombuffer(buf,dtype=float).reshape(12,3).copy()
            n = args[0].shape[1]
            if not (np.isfinite(y).all() and (abs(y[:,1:])<=1).all()
                    and (y[:,0]>=0).all() and (y[:,0]<n).all()):
                raise ValueError('bounds')
            pair = np.stack((truth,y))
            pair[:,:,0] += offset
            rows.append(pair)
            offset += n
        _,status,usage = os.wait4(pid,0)
        finished = True
        if status or usage.ru_maxrss >= 3*1024**2:
            raise ValueError('exit or memory')
        data = np.concatenate(rows,axis=1)
        if np.min(np.diff(data[1,:,0])) < 90:
            raise ValueError('separation')
        return data,offset,usage.ru_maxrss
    finally:
        parent.close()
        if not finished:
            try:
                os.kill(pid,signal.SIGKILL)
                os.waitpid(pid,0)
            except ProcessLookupError:
                pass


class Deadline(BaseException):
    pass


def expire(*args):
    raise Deadline()


signal.signal(signal.SIGALRM,expire)
signal.setitimer(signal.ITIMER_REAL, max(.01,580-time.monotonic()+start))
valid = {}
source = dict(name='source',family='integrity',passed=False)
cases.append(source)
try:
    stage_sources()
    source['passed'] = True
    # Two independent lanes share only imported libraries and read-only sources.
    receive,send = Pipe(duplex=False)
    lane = os.fork()
    if lane == 0:
        receive.close()
        os.setpgrp()
        try:
            for i in range(1,160,2):
                try:
                    send.send((i,evaluate(i),None))
                except Exception as error:
                    send.send((i,None,str(error)[:100]))
        finally:
            os._exit(0)
    send.close()
    try:
        for i in range(0,160,2):
            try:
                valid[i] = evaluate(i)
            except Exception as error:
                cases.append(dict(name=i,family='session',passed=False,error=str(error)[:100]))
            j,result,message = receive.recv()
            if result is None:
                cases.append(dict(name=j,family='session',passed=False,error=message))
            else:
                valid[j] = result
    finally:
        receive.close()
        try:
            os.killpg(lane,signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(lane,0)
    from nets.readout import cycles, assemble
    if valid:
        all_z = cycles(np.stack([v[0] for v in valid.values()]).reshape(-1,3)).reshape(-1,2,48,200)
    errors = {}
    for (i,(data,n,rss)),(zt,ze) in zip(valid.items(),all_z if valid else []):
        rt,re = data[:,:,0]
        wt,tt = assemble(rt,zt,n)
        we,te = assemble(re,ze,n)
        dr = re-rt
        peak = abs(ze.max(1)/zt.max(1)-1)
        errors[i] = [5*abs(dr).mean(),5*abs(np.diff(dr)).mean(),5*abs(te-tt).mean(),
                     np.sqrt(np.mean((we-wt)**2)),np.sqrt(np.mean((ze-zt)**2)),
                     np.sort(peak)[-8:].mean()]
        cases.append(dict(name=i,family='session',passed=True,rss_kib=rss,errors=errors[i]))
except (Deadline,Exception) as err:
    source['error'] = type(err).__name__+' '+str(err)[:100]
    errors = {}
    if len(cases)==161:
        source['passed'] = False
signal.alarm(0)
seen = {c['name'] for c in cases}
for i in range(160):
    if i not in seen:
        cases.append(dict(name=i,family='session',passed=False,error='unavailable'))
for group,bounds in limits.items():
    ids = [i for i in range(160) if group in groups(i)]
    for j,limit in enumerate(bounds):
        mean = float(np.mean([errors[i][j] for i in ids])) if all(i in errors for i in ids) else None
        cases.append(dict(name=axes[j],family=group,passed=mean is not None and mean<=limit,
                          value=mean,limit=limit,n=len(ids)))


def counts(items):
    p = sum(x['pass'] for x in items)
    return {'total':len(items),'pass':p,'fail':len(items)-p}


for item in cases:
    item['pass'] = item.pop('passed')
summary = counts(cases)
families = {f:counts([c for c in cases if c['family']==f]) for f in ['integrity','session',*limits]}
Path('results.json').write_text(json.dumps(dict(counts=summary,families=families,cases=cases,
                                                seconds=time.monotonic()-start),allow_nan=False))
Path('reward.txt').write_text('0.0\n' if summary['fail'] else '1.0\n')
