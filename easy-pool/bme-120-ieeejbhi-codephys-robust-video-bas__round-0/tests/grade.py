from pathlib import Path
import hashlib, json, os, signal, subprocess, sys, threading, time
root = Path(__file__).parent
sys.path[:0] = [str(root/'fixed'),str(root)]
from clips import names, target, expose, np
from score import axes, errors, pool, group, peak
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

def infer(payload):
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
            if peak_kib>3*1024**2:
                kill()
                return
    watcher = threading.Thread(target=monitor,daemon=True)
    watcher.start()
    start=time.monotonic()
    try:
        data,_ = proc.communicate(payload,timeout=500)
    finally:
        stop.set()
        kill()
        proc.wait()
        watcher.join()
        stats['worker_sec']=time.monotonic()-start
    if proc.returncode or len(data)!=36*428*8 or stats.get('peak_kib',0)>3*1024**2:
        raise RuntimeError('worker')
    result=np.frombuffer(data,'d').reshape(36,428)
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
    seeds=np.loadtxt(root/'seeds',dtype=int).reshape(12,3)
    payload=bytearray()
    truth=[]
    for k,b in np.ndindex(12,3):
        p=target(k,b,int(seeds[k,b]))
        inputs,G=expose(k,b,p)
        for a in inputs:payload.extend(a.tobytes())
        truth.append((p,G,inputs[1]))
    outputs=infer(payload)
    record('inference','interface',True)
    front,model=bench.WeightMapGenerator().eval(),bench.instrument()
    C=model.codebook.weight.double().numpy()
    values=[]
    for n,((p,G,ref),row) in enumerate(zip(truth,outputs)):
        family=names[n//3]
        gain=bench.read_map(front,row[:64].reshape(8,8),ref)
        if not np.array_equal(gain.ravel(),row[64:128]):
            raise ValueError('spatial readout')
        y,i=bench.read_signal(model,row[128:])
        _,j=bench.read_signal(model,p)
        a=errors(p,y,C,i,j,(gain-G)[~ref])
        values.append(a)
        limits(f'{family}/{n%3}',family,a[5:],peak,axes[5:])
    stats['clips_scored'] = len(values)
    values=np.array(values)[:,:5]
    for family,v in zip(names,values.reshape(12,3,5)):
        limits(family,family,v.mean(0),group,axes)
    limits('pooled','pooled',values.mean(0),pool,axes)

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
