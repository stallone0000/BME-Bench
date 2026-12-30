import io
import sys, os, signal, struct, subprocess, json, time, threading
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from scipy.optimize import linear_sum_assignment
from processing import tile
from fields import acquire, FIELDS

axes = 'registration miss fdr localization photometry profile'.split()
limits = np.array([.0175,.083,.029,.168,.143,.105])
means = np.array([.013,.066,.015,.143,.133,.086])
logs = Path('/logs/verifier')
work = Path(sys.argv[1])
cases = {name:dict(name=name,passed=False,error='incomplete') for name in [*FIELDS,'mean']}
peak = 0
stop = threading.Event()
start = time.monotonic()


def monitor(proc):
    global peak
    while not stop.wait(.08):
        try:
            pids = [int(p) for p in os.listdir('/proc') if p.isdigit()]
            rss = 0
            for pid in pids:
                try:
                    if pid==os.getpid() or os.stat(f'/proc/{pid}').st_uid==65534:
                        rss += int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                except (OSError,IndexError):
                    pass
            peak = max(peak,rss*os.sysconf('SC_PAGE_SIZE'))
            if peak>3*1024**3:
                os.killpg(proc.pid,signal.SIGKILL)
                break
        except ProcessLookupError:
            break


def stage():
    dest = work/'processing'
    dest.mkdir()
    for name in ['__init__','kernels','tile','registration','spot_decoding']:
        src = Path('/workspace/processing')/(name+'.py')
        if src.is_symlink() or not src.is_file() or src.stat().st_size>1048576:
            raise ValueError('invalid source '+name)
        data = src.read_bytes()
        if name in ('__init__','kernels','tile') and data!=(Path('processing')/src.name).read_bytes():
            raise ValueError('modified fixed file '+name)
        (dest/src.name).write_bytes(data)
    return subprocess.Popen(['/usr/bin/python3','-IB','-c',Path("worker.py").read_text()],cwd=work,
        user=65534,group=65534,extra_groups=[],start_new_session=True,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={
        'PATH':'/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})


def call(proc,*args):
    for arg in args:
        buf = io.BytesIO()
        np.lib.format.write_array(buf,np.asarray(arg),allow_pickle=False)
        proc.stdin.write(buf.getbuffer())
    proc.stdin.flush()
    head = proc.stdout.read(4)
    if len(head)!=4:
        raise ValueError('worker exited')
    length, = struct.unpack('<I',head)
    if len(args)==2:
        if length!=336:
            raise ValueError('registration response')
        shape = (7,2,3)
    else:
        if not 192<=length<=4096*192 or length%192:
            raise ValueError('trace response')
        shape = (-1,24)
    data = proc.stdout.read(length)
    if len(data)!=length:
        raise ValueError('truncated response')
    return np.frombuffer(data,'<f8').reshape(shape).copy()


def score(proc,name):
    fid,raw,cal,(coeff,pos,lab,amp,cells) = acquire(name)
    coarse = tile.initial(fid)
    flow = tile.geometry(fid,coarse,call(proc,fid,coarse))
    target = tile.geometry(fid,np.zeros_like(coarse),coeff)
    reg = np.mean(np.sum((flow[1:]-target[1:])**2,axis=1))**.5
    stack = tile.apply_shifts_by_image_index(raw,flow)
    rows = call(proc,stack,*cal)
    xyz,ids,brightness,counts = tile.export(rows,cal[0],209,cal[-1])
    truth = np.zeros_like(counts)
    np.add.at(truth,(cells-1,lab),1)
    ds,errors = [],[]
    for k in np.intersect1d(ids,lab):
        a,b = np.flatnonzero(ids==k),np.flatnonzero(lab==k)
        d2 = np.sum(((xyz[a,None]-pos[b])*[2,1,1])**2,axis=2)
        ii,jj = linear_sum_assignment(np.where(d2<=1.25**2,d2,1e6))
        ok = d2[ii,jj]<=1.25**2
        ds.extend(d2[ii,jj][ok])
        errors.extend(np.log(brightness[a[ii[ok]]]/amp[b[jj[ok]]])**2)
    if not ds:
        raise ValueError('no matches')
    return np.array([reg,1-len(ds)/len(pos),1-len(ds)/len(rows),
                     np.sqrt(np.mean(ds)),np.sqrt(np.mean(errors)),abs(counts-truth).sum()/len(pos)])


def record(name,values,bounds):
    failed = [key for key,x,y in zip(axes,values,bounds) if not x<=y]
    cases[name] = dict(name=name,passed=not failed,failed=failed,metrics=dict(zip(axes,values)))
    print(name,values,failed,flush=True)


def save():
    passed = sum(c['passed'] for c in cases.values())
    total = len(cases)
    result = dict(counts=dict(total=total,**{'pass':passed,'fail':total-passed}),
                  families={n:int(c['passed']) for n,c in cases.items()},cases=list(cases.values()),
                  peak_bytes=peak,seconds=time.monotonic()-start)
    (logs/'partial').write_text(json.dumps(result,allow_nan=False,indent=2))
    (logs/'partial').replace(logs/'results.json')
    if passed==total:
        (logs/'reward.txt').write_text('1.0\n')


def deadline(signum, frame):
    raise TimeoutError("580 s verification budget")

signal.signal(signal.SIGTERM, deadline)

proc = None
name = 'mean'
try:
    proc = stage()
    threading.Thread(target=monitor,args=(proc,),daemon=True).start()
    scores = []
    for name in FIELDS:
        scores.append(score(proc,name))
        record(name,scores[-1],limits)
        save()
    name = 'mean'
    if proc.wait(timeout=8)!=0 or peak>3*1024**3:
        raise ValueError('worker exit or memory budget')
    record(name,np.mean(scores,axis=0),means)
except Exception as e:
    cases[name]['error'] = f'{type(e).__name__}: {e}'
    print(cases[name],flush=True)
finally:
    stop.set()
    if proc:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    save()
