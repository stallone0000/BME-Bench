import hashlib,json,os,signal,subprocess,sys,time,threading
from pathlib import Path
import numpy as np
sys.path[:0]=['fixed','.']
import bench,phantom,metrics

log = Path('/logs/verifier')
families = {}
cases = []
def check(f,name,ok,**details):
    cases.append(dict(family=f,name=name,**{'pass':bool(ok)},**details))
    families[f] = families.get(f,True) and bool(ok)

def digest(data):
    return hashlib.sha256(data).digest()

def verify_source():
    for name in ('pulse.py','spatial.py','bench.py','calibration.npy'):
        path = Path('/workspace')/name
        if path.is_symlink() or not path.is_file():
            raise ValueError(name)
        original = (Path('fixed')/name).read_bytes()
        data = path.read_bytes()
        if name in ('pulse.py','spatial.py'):
            a,b = [b'        # '+word+b' SUBMISSION\n' for word in (b'BEGIN',b'END')]
            left = original.split(a)[0]+a
            right = b'\n'+b+original.split(b)[1]
            if data.count(b'# BEGIN SUBMISSION')!=1 or data.count(b'# END SUBMISSION')!=1:
                raise ValueError(name)
            data,original = data[:len(left)]+data[-len(right):],left+right
        if digest(original)!=digest(data):
            raise ValueError(name)

def rss():
    total=0
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            if int(d.name)==os.getpid() or d.stat().st_uid==65534:
                total += int((d/'statm').read_text().split()[1])
        except (OSError,IndexError):
            continue
    return total*os.sysconf('SC_PAGE_SIZE')

def evaluate(w):
    codec = bench.instrument()
    front = bench.WeightMapGenerator().eval()
    K = codec.codebook.weight.numpy().astype(float)
    errors=[]
    for f,n in np.ndindex(6,6):
        gains,truth,blocks=[],[],[]
        for inputs,(target,p,A) in phantom.run(f,n):
            w.stdin.write(b''.join(v.tobytes() for v in inputs))
            w.stdin.flush()
            raw = w.stdout.read(428*8)
            if len(raw)!=428*8:
                raise ValueError('worker stopped at block '+str(len(errors)+len(blocks)))
            reply = np.frombuffer(raw,'d')
            if not np.isfinite(reply).all():
                raise ValueError('nonfinite response')
            _,ref,_,_,u,h,_=inputs
            mask = ~ref
            g = bench.read_map(front,reply[:64].reshape(8,8),ref)
            if not np.array_equal(g.ravel(),reply[64:128]):
                raise ValueError('readout mismatch')
            if not ((g[mask]>0)&(g[mask]<12)).all() or (len(gains)==1 and (g>gains[0]).any()):
                raise ValueError('physical bounds')
            y,i = bench.read_signal(codec,reply[128:])
            _,j = bench.read_signal(codec,p)
            gains.append(g)
            truth.append(target)
            blocks.append((metrics.signal(y,p,i,j,K),u,h,y,A))
        q = np.zeros((8,8))
        for e,(values,u,h,y,A) in enumerate(blocks):
            pred,q = phantom.field(*gains,q,u,h,y)
            delta = gains[e]-truth[e]
            if e==2:
                delta *= (truth[0]-truth[1])/12
            errors.append(values+[metrics.rms(delta[mask]),metrics.rms((pred-A)[:,mask])])
    return metrics.reduce_errors(errors)

def main():
    verify_source()
    check('integrity','protected files',True)
    start = time.monotonic()
    w = subprocess.Popen([sys.executable,'-IB','-c',Path('worker.py').read_text()],
        cwd='/workspace',stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        user=65534,group=65534,extra_groups=[],start_new_session=True,env=dict(os.environ,HOME='/tmp'))
    stop = threading.Event()
    peak = 0
    def kill():
        try:
            os.killpg(w.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    def monitor():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak,rss())
            if peak>3*2**30 or time.monotonic()-start>500:
                kill()
                return
            stop.wait(.05)
    thread = threading.Thread(target=monitor,daemon=True)
    thread.start()
    try:
        values = evaluate(w)
        w.stdin.close()
        if w.wait(timeout=max(.01,500-(time.monotonic()-start)))!=0:
            raise ValueError('worker exit')
    finally:
        kill()
        stop.set()
        thread.join()
        elapsed = time.monotonic()-start
        check('resources','seconds',elapsed<=500,value=elapsed)
        check('resources','rss_bytes',peak<=3*2**30,value=peak)
    check('interface','108 causal readouts and physical constraints',True)
    for k,(name,row) in enumerate(zip(['pooled']+phantom.names,values)):
        for axis,v,limit in zip(metrics.axes,row,metrics.limits[int(k>0)]):
            check(name,axis,v<=limit,value=float(v),limit=float(limit))

try:
    main()
except Exception as error:
    check('execution',str(error)[:160],False)
passed=sum(c['pass'] for c in cases)
counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed}
(log/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases),allow_nan=False,indent=2))
if not counts['fail']:
    (log/'reward.txt').write_text('1.0\n')
