import sys, os, hashlib, subprocess, json, threading, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
sys.path.insert(0,'/tests')
from phantom import case,names

axes = ['motion','supervision','overlap','flicker','tail']
pool = np.array([.036,.0195,.0179,.0365,.167])
limits = np.array([.174,.031,.0222,.086,.204])
logs = Path('/logs/verifier')
torch.set_num_threads(1)

def snapshot(root):
    live = Path('/workspace/src')
    if any(p.is_symlink() for p in (live,live/'utils')):
        raise ValueError('source directory')
    changed = []
    for line in Path('/tests/sources.sha256').read_text().splitlines():
        digest,path = line.split()
        p = Path('/workspace')/path
        if p.is_symlink() or not p.is_file():
            raise ValueError(path)
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            changed.append(path)
        dest = root/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o644)
    root.chmod(0o755)
    if sorted(changed)!=['src/train.py','src/utils/ultrasound_flow.py']:
        raise ValueError('source integrity')
    sys.path.insert(0,str(root))

def evaluate(cal,dep,flow,soft):
    from src.engine import adapt, deploy, warp_image_with_flow
    for arr,lo,hi in ((flow,-24,24),(soft,0,1)):
        if not (lo<=arr.min() and arr.max()<=hi):
            raise ValueError('range or nonfinite')
    dy,dx = np.gradient(flow,axis=(2,3))
    det = (1-dx[:,0])*(1-dy[:,1])-dy[:,0]*dx[:,1]
    img,t,r,f,z,truth = cal
    motion = np.linalg.norm(flow-truth,axis=1)[z[1:]>=-5].mean()
    supervision = np.abs(soft-expit(z))[np.abs(z)<=3].mean()
    w = adapt(img,t,r,f,flow,soft)
    _,teacher,_,features,z,true_flow = dep
    logits = deploy(torch.from_numpy(teacher),torch.from_numpy(features),w).numpy()
    if not np.isfinite(logits).all():
        raise ValueError('deployment')
    p = expit(logits)
    mask,ref = logits>0,z>0
    a,b = mask.sum((1,2)),ref.sum((1,2))
    overlap = (mask^ref).sum((1,2))/(a+b)
    prev = warp_image_with_flow(torch.from_numpy(p[:-1,None]),true_flow)[:,0].numpy()
    band = np.abs(z)<=3
    flicker = np.abs(p[1:]-prev)[band[1:]].mean()
    tail = np.sort(np.abs(p-expit(z))[band])
    metrics = np.array([motion,supervision,overlap.mean(),flicker,tail[int(np.ceil(.95*(len(tail)-1)))]])
    bounds = [float(det.min()),float(det.max()),float(np.abs(a/b-1).max()),float(overlap.max())]
    if not np.isfinite(metrics).all() or not np.isfinite(bounds).all():
        raise ValueError('nonfinite')
    return metrics,bounds

def watch(proc,peak):
    while proc.poll() is None:
        try:
            mem = sum(int(Path('/proc/%s/statm'%pid).read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                      for pid in (os.getpid(),proc.pid))
        except (OSError,IndexError):
            return
        peak[0] = max(peak[0],mem)
        if mem>=3*1024**3:
            proc.kill()
            return
        time.sleep(.05)

def infer(proc,cal):
    for data in (cal[0],cal[1],cal[2][:,:,::-1],cal[3]):
        proc.stdin.write(data.tobytes())
    proc.stdin.flush()
    def read(shape):
        return np.frombuffer(proc.stdout.read(4*int(np.prod(shape))),'f').copy().reshape(shape)
    return read((9,2,80,96)),read((10,80,96))

def main(root):
    records,families = [],{}
    peak = [0]
    proc = None
    error = None
    try:
        snapshot(root)
        (root/'worker.py').write_bytes(Path('/tests/worker.py').read_bytes())
        (root/'worker.py').chmod(0o644)
        proc = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,user=65534,group=65534,
            extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=dict(os.environ,HOME='/tmp'))
        threading.Thread(target=watch,args=(proc,peak),daemon=True).start()
        for i in range(4*len(names)):
            cal,dep = case(i)
            values,(low,high,area,worst) = evaluate(cal,dep,*infer(proc,cal))
            records.append(dict(id=i,family=names[i//4],metrics=values.tolist(),det_min=low,
              det_max=high,area=area,worst=worst,ok=low>=.55 and high<=1.55 and area<=.10 and worst<=.065))
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('worker exit')
    except Exception as exc:
        error = str(exc)[:180] or type(exc).__name__
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    for i in range(len(records),4*len(names)):
        records.append(dict(id=i,family=names[i//4],ok=False,error=error))
    def summarize(rows,cap):
        if len(rows) not in (4,len(names)) or any('metrics' not in row for row in rows):
            return dict(ok=False)
        v = np.mean([row['metrics'] for row in rows],axis=0,dtype=float)
        return dict(metrics=v.tolist(),failed=[k for k,m,c in zip(axes,v,cap) if m>c],ok=bool((v<=cap).all()))
    for i,key in enumerate(names):
        families[key] = summarize(records[4*i:4*i+4],limits)
    families['pooled'] = summarize(list(families.values()),pool)
    checks = records+list(families.values())+[dict(ok=error is None)]
    passed = sum(bool(row['ok']) for row in checks)
    result = dict(counts={'total':len(checks),'pass':passed,'fail':len(checks)-passed},
        axes=axes,cases=records,families=families,error=error,peak_bytes=peak[0])
    (logs/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    if passed==len(checks):
        (logs/'reward.txt').write_text('1.0\n')

if __name__=='__main__':
    main(Path(sys.argv[1]))
