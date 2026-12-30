from pathlib import Path
import hashlib, json, os, signal, subprocess, sys, threading, time
root = Path(__file__).parent
sys.path[:0] = [str(root/'fixed'),str(root)]
from clips import names, runs, cycle, np
from score import axes, errors, pool, group
import bench, torch

torch.set_num_threads(1)
torch.manual_seed(0)
cases = []
stats = {}
def record(name,family,ok,**details):
    cases.append(dict(name=name,family=family,**{'pass':bool(ok)},**details))

def digest(path):
    data = path.read_bytes()
    if path.name in ('pulse.py','spatial.py'):
        begin,end = [b'        # '+word+b' SUBMISSION\n' for word in (b'BEGIN',b'END')]
        lines = data.splitlines(keepends=True)
        if lines.count(begin)!=1 or lines.count(end)!=1 or lines.index(begin)>=lines.index(end):
            raise ValueError('markers')
        data = b''.join(lines[:lines.index(begin)+1]+lines[lines.index(end):])
    return hashlib.sha256(data).digest()

def usage():
    total = 0
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            info = dict(line.split(':',1) for line in path.read_text().splitlines() if ':' in line)
            if info['Uid'].split()[0]=='65534' or path.parent.name==str(os.getpid()):
                total += int(info.get('VmRSS','0').split()[0])
        except (OSError,KeyError):
            continue
    return total

def infer(trials):
    proc = subprocess.Popen([sys.executable,'-IB','-c',(root/'infer.py').read_text()],
        cwd='/workspace',user=65534,group=65534,extra_groups=[],start_new_session=True,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    stop = threading.Event()
    def kill():
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
    def monitor():
        peak_kib = 0
        while not stop.wait(.05):
            peak_kib = max(peak_kib,usage())
            stats['peak_kib']=peak_kib
            if peak_kib>3*1024**2 or time.monotonic()-start>500:
                kill()
                return
    watcher = threading.Thread(target=monitor,daemon=True)
    start=time.monotonic()
    watcher.start()
    try:
        data = bytearray()
        for trial in trials:
            proc.stdin.write(b'C')
            for inputs, *_ in trial:
                for a in inputs:
                    proc.stdin.write(a.tobytes())
                proc.stdin.flush()
                row = proc.stdout.read(428*8)
                if len(row)!=428*8:
                    raise RuntimeError('incomplete epoch')
                data.extend(row)
        proc.stdin.close()
        proc.wait(timeout=max(.01,500-(time.monotonic()-start)))
        if proc.stdout.read(1):
            raise RuntimeError('extra data')
        stats['output_sha256']=hashlib.sha256(data).hexdigest()
    finally:
        stop.set()
        kill()
        proc.wait()
        watcher.join()
        stats['worker_sec']=time.monotonic()-start
    if proc.returncode or stats["worker_sec"]>500 or stats.get('peak_kib',0)>3*1024**2:
        raise RuntimeError('worker')
    result=np.frombuffer(data,'d').reshape(len(trials),3,428)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite')
    return result

def limits(name,family,values,bounds,labels):
    for axis,value,bound in zip(labels,values,bounds):
        record(name+'/'+axis,family,value<=bound,value=float(value),ceiling=float(bound))

def main():
    for file in ('bench.py','calibration.npy','pulse.py','spatial.py'):
        candidate=Path('/workspace')/file
        record(file,'integration',not candidate.is_symlink() and digest(candidate)==digest(root/'fixed'/file))
    if not all(x['pass'] for x in cases):return
    seed=int((root/'seeds').read_text())
    trials = [list(cycle(seed,k,b)) for k,b in np.ndindex(len(names),runs)]
    outputs=infer(trials)
    record('inference','interface',True)
    front,model=bench.WeightMapGenerator().eval(),bench.instrument()
    C=model.codebook.weight.double().numpy()
    values=[]
    for n,(trial,rows) in enumerate(zip(trials,outputs)):
        family=names[n//runs]
        ref=trial[0][0][1]
        decoded=[]
        for (_,p,_,_),row in zip(trial,rows):
            gain=bench.read_map(front,row[:64].reshape(8,8),ref)
            if not np.array_equal(gain.ravel(),row[64:128]):
                raise ValueError('spatial readout')
            y,i=bench.read_signal(model,row[128:])
            _,j=bench.read_signal(model,p)
            decoded.append((gain,y,i,j))
        B,L,R = [d[0][~ref] for d in decoded]
        ok = np.all((L>0)&(L<=B)&(B<12)&(R>0)&(R<12))
        scores=errors(trial,decoded,C)
        record(f'{family}/{n%runs}/physical',family,ok,epochs=scores.tolist())
        values.append(scores)
    stats['clips_scored'] = len(values)*3
    values=np.array(values).reshape(len(names),runs,3,len(axes))
    for family,v in zip(names,values):
        worst_run = v.mean(axis=1).max(axis=0)
        worst_block = v.mean(axis=0).max(axis=0)
        risk = (2 * v.mean(axis=(0,1)) + np.maximum(worst_run, worst_block)) / 3
        limits(family,family,risk,group,axes)
    limits('pooled','pooled',values.mean(axis=(0,1,2)),pool,axes)

try:
    main()
except Exception as exc:
    record(type(exc).__name__,'execution',False)
def counts(rows):
    passed=sum(x['pass'] for x in rows)
    return {'total':len(rows),'pass':passed,'fail':len(rows)-passed}
families={f:counts([x for x in cases if x['family']==f]) for f in sorted(set(x['family'] for x in cases))}
result=dict(counts=counts(cases),families=families,cases=cases,stats=stats)
Path('results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
Path('reward.txt').write_text('0.0\n' if counts(cases)['fail'] else '1.0\n')
