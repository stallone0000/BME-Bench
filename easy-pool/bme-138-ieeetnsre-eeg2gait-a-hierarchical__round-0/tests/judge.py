import sys, ast, json, subprocess, time, os, signal, tempfile
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
import torch
from bouts import bout,names
from graph import SensorGraph
from trajectory import Trajectory

root = Path(sys.argv[1])
cases = []
families = {}
def check(name,ok,**data):
    families[name] = bool(ok)
    cases.append(dict(name=name,**{'pass':bool(ok)},**data))

def validate(name):
    raw = (Path('/workspace')/name).read_bytes()
    def parts(data):
        left,body = data.split(b'        # BEGIN EDIT\n')
        body,right = body.split(b'        # END EDIT')
        return left,body,right
    a,b,c = parts(raw)
    x,_,y = parts(Path('/tests',name).read_bytes())
    if (a,c)!=(x,y) or any(line.strip() and not line.startswith(b' '*8) for line in b.splitlines()):
        raise ValueError('outside edits')
    tree = ast.parse(raw.decode())
    compile(tree,name,'exec')
    return raw

def stage(method,inputs,width):
    wd = root/method
    wd.mkdir()
    for name,data in files.items():
        (wd/name).write_bytes(data)
    with tempfile.TemporaryFile(dir=root) as src, tempfile.TemporaryFile(dir=root) as dst:
        for row in inputs:
            for arr in row:
                np.save(src,arr,allow_pickle=False)
        src.seek(0)
        p = subprocess.Popen([sys.executable,'-IB','/tests/worker.py',method],
            cwd=wd,stdin=src,stdout=dst,stderr=subprocess.DEVNULL,start_new_session=True)
        peak = 0
        stat = Path("/sys/fs/cgroup/memory.stat")
        def anon():
            return int(dict(line.split() for line in stat.read_text().splitlines())["anon"])//1024 if stat.exists() else 0
        base = anon()
        try:
            while p.poll() is None:
                try:
                    status = Path(f'/proc/{p.pid}/status').read_text()
                    peak = max(peak,anon()-base,int(status.split('VmHWM:')[1].split()[0]))
                except (OSError,IndexError):
                    pass
                if peak>3*1024**2:
                    raise ValueError(method+' memory limit')
                time.sleep(.05)
        finally:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        if p.returncode or dst.tell()!=48*1100*width*8:
            raise ValueError(method+' invalid output or crash')
        dst.seek(0)
        out = np.fromfile(dst,dtype=np.float64).reshape(48,1100,width)
        if not np.isfinite(out).all():
            raise ValueError(method+' nonfinite')
        check(method,True,peak_kib=peak)
        return out

axes = ['mm','uV','deg','deg_s','waveform']
def rms(x):
    return np.sqrt(np.mean(x*x))

def limits(name,values,caps):
    errors = np.mean(values,axis=0)
    check(name,np.all(errors<=caps),errors=dict(zip(axes,errors)),ceilings=caps)

try:
    files = {n:validate(n) for n in ('graph.py','trajectory.py')}
    check('integrity',True)
    data = [bout(i) for i in range(48)]
    raw = stage('restore',(v[0] for v in data),14)
    flat = raw.reshape(48,-1)
    z = flat[:,:13200].reshape(48,1100,12)
    d = flat[:,13200:].reshape(48,1100,2)
    def encoded():
        for zi,((_,xyz,lead,*_),atlas,_) in zip(z,data):
            yield SensorGraph(xyz,lead).encode(zi@lead.T),xyz,lead,atlas
    angles = stage('decode',encoded(),6)
    loss = Trajectory()
    scores = []
    for i,(((_,_,lead,*_),_,(D,X,Y)),a) in enumerate(zip(data,angles)):
        v = np.diff(a,axis=0)*100
        maxima = [float(np.max(abs(q))) for q in (z[i],d[i],a,v)]
        pred,target = (torch.tensor(q.T,dtype=torch.float32) for q in (a,Y))
        scores.append([rms(d[i]-D),rms(z[i]@lead.T-X),np.mean(abs(a-Y)),
          rms(v-np.diff(Y,axis=0)*100),float(loss(pred,target)-loss(target,target))])
        check(names[i//4]+'/'+str(i%4),np.all(np.array(maxima)<=[1.6,5,95,700]),
              maxima=maxima,errors=dict(zip(axes,scores[-1])))
    pooled = []
    for i,name in enumerate(names):
        rows = scores[4*i:4*i+4]
        limits(name,rows,[.507,.100,.370,6.65,4.25])
        pooled.append(np.mean(rows,axis=0))
    limits('pooled',pooled,[.400,.0785,.298,5.34,3.57])
except Exception as exc:
    check('execution',False,error=str(exc)[:160])
passed = sum(families.values())
report = dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              families=families,cases=cases)
Path('results.json').write_text(json.dumps(report,allow_nan=False))
if passed==len(cases):
    Path('reward.txt').write_text('1.0\n')
