import ast, io, json, os, resource, signal, subprocess, sys, time
from pathlib import Path
sys.path[:0] = ['/tests','/opt/decoder']
from acquire import groups, acquire
from metrics import measure, names, pooled, local
import numpy as np
import decode

ws = Path('/workspace')
ref = Path('/opt/decoder')
logs = Path('/logs/verifier')
cases = []
def check(group,name,ok,**details):
    cases.append(dict(family=group,name=name,**{'pass':bool(ok)},**details))

def intact():
    for file in ('decode.py','weights.bin'):
        if (ws/file).read_bytes()!=(ref/file).read_bytes():
            return False
    for file,hole in [('train_utils/data_loader.py','demix'),('train_utils/model_handler.py','condition')]:
        def methods(root):
            classes = ast.parse((root/file).read_text()).body
            return {(c.name,m.name):ast.dump(m) for c in classes if isinstance(c,ast.ClassDef)
                    for m in c.body if isinstance(m,ast.FunctionDef) and m.name!=hole}
        if not methods(ref).items() <= methods(ws).items():
            return False
    return True

def inputs():
    records = [acquire(g,i) for g in range(12) for i in range(5)]
    order = list(np.random.default_rng(133761).permutation(60))
    order.insert(47,order[6])
    stream = io.BytesIO()
    for j in order:
        buf = io.BytesIO()
        np.savez(buf,**records[j][0])
        stream.write(buf.tell().to_bytes(4,'little')+buf.getvalue())
    return records,order,stream.getvalue()

def execute(payload):
    # Bound output before accepting any candidate data in the scoring process.
    size = 61*1925*8
    path = Path(sys.argv[1])/'reply'
    def restrict():
        resource.setrlimit(resource.RLIMIT_FSIZE,(size,size))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    start = time.monotonic()
    source = path.with_name('sensors')
    source.write_bytes(payload)
    with path.open('wb') as out, source.open('rb') as inp:
        proc = subprocess.Popen([sys.executable,'-IB','-c',Path('runner.py').read_text()],
                 cwd=ws,stdin=inp,stdout=out,stderr=subprocess.DEVNULL,
                 preexec_fn=restrict,start_new_session=True,env=dict(os.environ,HOME='/tmp'))
        try:
            while True:
                if time.monotonic()-start>570:
                    raise TimeoutError
                try:
                    proc.wait(timeout=.1)
                    break
                except subprocess.TimeoutExpired:
                    with open(f'/proc/{proc.pid}/status') as info:
                        for line in info:
                            if line.startswith('VmHWM:') and int(line.split()[1])>3*1024**2:
                                raise MemoryError
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    elapsed = time.monotonic()-start
    check('execution','runtime',elapsed<=570,seconds=elapsed)
    check('execution','memory',peak<=3*1024**2,peak_kib=peak)
    if proc.returncode or path.stat().st_size!=size:
        raise RuntimeError(f'worker status {proc.returncode}, bytes {path.stat().st_size}')
    return np.fromfile(path,'<f8').reshape(61,1925)

def main():
    check('execution','frozen operations',intact())
    records,order,payload = inputs()
    raw = execute(payload)
    check('execution','replay',np.array_equal(raw[6],raw[47]))
    answers = np.empty((60,1925))
    answers[order[:47]+order[48:]] = np.delete(raw,47,0)
    model = decode.load()
    errors = np.full((60,6),np.nan)
    for j,vec in enumerate(answers):
        group = groups[j//5]
        _,y,d = records[j]
        h = vec[-5:]
        if not np.isfinite(vec).all() or max(abs(h))>5:
            check(group,str(j),False,error='nonfinite or outside offset bounds')
            continue
        p = decode.decode(model,vec[:960],vec[960:1920])
        if not np.isfinite(p).all():
            check(group,str(j),False,error='decoder nonfinite')
            continue
        errors[j],limits = measure(y,d,p,h,vec[:960],vec[960:1920])
        check(group,str(j),np.all(np.array(limits)<=[3.10,.76,1]),
              integrity=limits,errors=dict(zip(names,errors[j])))
    for i,group in enumerate(groups+['pooled']):
        vals = errors[5*i:5*i+5] if i<12 else errors
        for name,value,limit in zip(names,vals.mean(0),local if i<12 else pooled):
            check(group,name,value<=limit,value=value if np.isfinite(value) else None,limit=limit)

try:
    main()
except Exception as exc:
    check('execution','pipeline',False,error=str(exc)[:300],kind=type(exc).__name__)
families = {}
for c in cases:
    f = families.setdefault(c['family'],dict(total=0,**{'pass':0,'fail':0}))
    f['total']+=1
    f['pass' if c['pass'] else 'fail']+=1
passed = sum(c['pass'] for c in cases)
counts = dict(total=len(cases),**{'pass':passed,'fail':len(cases)-passed})
print(counts)
(logs/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases),allow_nan=False))
if passed==len(cases)==142:
    (logs/'reward.txt').write_text('1.0\n')
