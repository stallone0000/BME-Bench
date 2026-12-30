import json,os,sys,time,threading,subprocess,signal,hashlib,struct,stat
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'/tests')
from acquisition import field, REGIMES

fixed = {'__init__':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
         'kernels':'061e46f69eb0a7c945949d75cb506c26152a250c97c746d3f6dc3d9895432095',
         'tile':'e561ceee5164fa256c82f6887f85500db83fc058e5a9bd8863e7a3946e6f8f8d'}
axes = ['registration','miss','false_discovery','localization','photometry','cell_profile']
limits = [[.013,.066,.015,.143,.133,.086],[.0175,.083,.029,.168,.143,.105]]
cases = []
errors = []
start = time.monotonic()
stage = Path(sys.argv[1])
peak = 0
proc = None

def stage_files():
    folder = stage/'processing'
    folder.mkdir()
    stage.chmod(0o755)
    for name in [*fixed,'registration','spot_decoding']:
        path = Path('/workspace/processing')/(name+'.py')
        info = path.lstat()
        assert stat.S_ISREG(info.st_mode) and info.st_size<=2**20
        data = path.read_bytes()
        if name in fixed:
            assert hashlib.sha256(data).hexdigest()==fixed[name]
        (folder/path.name).write_bytes(data)
    sys.path.insert(0,str(stage))

def score(tile,flow,fid,truth,exported):
    coeff,q,l,a,c = truth
    pos,ids,amp,counts = exported
    exact = tile.geometry(fid,np.zeros((7,2)),coeff)
    reg = np.sqrt(np.mean(np.sum((flow[1:]-exact[1:])**2,axis=1)))
    ds,logs = [],[]
    for label in range(209):
        u,v = np.flatnonzero(ids==label),np.flatnonzero(l==label)
        if not len(u) or not len(v):
            continue
        d = np.sum(((pos[u,None]-q[v])*[2,1,1])**2,axis=2)
        i,j = linear_sum_assignment(np.where(d<=1.25**2,d,1e6))
        ok = d[i,j]<=1.25**2
        ds.extend(d[i,j][ok])
        logs.extend(np.log(amp[u[i[ok]]]/a[v[j[ok]]]))
    m = len(ds)
    if not m:
        raise ValueError('no pairs')
    target = np.zeros_like(counts)
    np.add.at(target,(c-1,l),1)
    return [float(x) for x in [reg,1-m/len(q),1-m/len(pos),np.sqrt(np.mean(ds)),
            np.sqrt(np.mean(np.square(logs))),abs(counts-target).sum()/len(q)]]

def monitor():
    global peak
    while proc.poll() is None:
        try:
            rss = sum(int(Path('/proc',str(pid),'statm').read_text().split()[1])
                      for pid in (os.getpid(),proc.pid))*os.sysconf('SC_PAGE_SIZE')
            peak = max(peak,rss)
            if peak>3*2**30 or time.monotonic()-start>580:
                os.killpg(proc.pid,signal.SIGKILL)
                break
        except (OSError,IndexError):
            break
        time.sleep(.05)

def exchange(shape,*arrays):
    for a in arrays:
        from io import BytesIO
        buf = BytesIO()
        np.save(buf,a,allow_pickle=False)
        proc.stdin.write(struct.pack("<I",buf.tell()))
        proc.stdin.write(buf.getbuffer())
    proc.stdin.flush()
    n, = struct.unpack('<I',reader.read(4))
    if (shape and n!=336) or not 0<n<=4096*192 or (not shape and n%192):
        raise ValueError('invalid output length')
    raw = reader.read(n)
    if len(raw)!=n:
        raise ValueError('short output')
    return np.frombuffer(raw,'<f8').reshape(shape or (-1,24))

def evaluate(tile,i):
    fid,raw,codes,psf,gains,mix,noise,mask,truth = field(i)
    coarse = tile.initial(fid)
    residual = exchange((7,2,3),fid,coarse)
    flow = tile.geometry(fid,coarse,residual)
    stack = tile.apply_shifts_by_image_index(raw,flow)
    rows = exchange(None,stack,codes,psf,gains,mix,noise,mask)
    return score(tile,flow,fid,truth,tile.export(rows,codes,209,mask))

def record(name,values):
    for key,x,b in zip(axes,values or [None]*6,limits[name!='mean']):
        cases.append(dict(family=name,axis=key,value=x,limit=b,**{'pass':x is not None and x<=b}))

try:
    stage_files()
    from processing import tile
    r,w = os.pipe()
    reader = os.fdopen(r,'rb')
    proc = subprocess.Popen([sys.executable,'-IB','/tests/worker.py',str(w)],
            cwd=stage,user=65534,group=65534,extra_groups=[],start_new_session=True,
            env={k:'1' for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},
            stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,pass_fds=(w,))
    os.close(w)
    threading.Thread(target=monitor,daemon=True).start()
    for i in range(12):
        errors.append(evaluate(tile,i))
    proc.stdin.close()
    assert proc.wait(timeout=5)==0
    assert time.monotonic()-start<=580 and peak<=3*2**30
    success = True
except Exception as exc:
    print(type(exc).__name__,str(exc)[:200],flush=True)
    success = False
finally:
    if proc:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
for i,row in enumerate(REGIMES):
    record(row[0],errors[i] if i<len(errors) else None)
record('mean',np.mean(errors,axis=0).tolist() if len(errors)==12 else None)
cases.append({'family':'execution','pass':success})
passed = sum(x['pass'] for x in cases)
families = {x['family']:all(v['pass'] for v in cases if v['family']==x['family']) for x in cases}
output = dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              families=families,cases=cases,peak_bytes=peak,seconds=time.monotonic()-start)
logs = Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False))
(logs/'reward.txt').write_text('1.0\n' if passed==len(cases) else '0.0\n')
