import json,sys,time,subprocess,os,signal,traceback
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from phantom import generate,names

labels=['missed_area','excess_area','center','diameter','boundary','displacement','misses','false_positives']
limits=[[.0158,.0100,.0408,.0578,.038,.04895],[.014,.0081,.032,.054,.0345,.041]]
def size(a):
    l,h=np.split(a,2)
    return np.prod(h-l)
def overlap(a,b):
    l,h=np.split(a,2)
    m,k=np.split(b,2)
    return np.prod(np.maximum(0,np.minimum(h,k)-np.maximum(l,m)))
def iou(a,b):
    x=overlap(a,b)
    return x/(size(a)+size(b)-x)
def envelope(track):
    a=np.array(list(track.values()))
    return np.r_[a[:,:2].min(0),min(track),a[:,2:].max(0),max(track)+1]
def validate(out):
    assert out.dtype==np.float64 and out.ndim==2 and out.shape[1]==6 and np.isfinite(out).all()
    paths={}
    planes=[[] for _ in range(18)]
    for oid,z,*coords in out:
        assert oid==int(oid)>0 and 0<=z==int(z)<18
        x,y,X,Y=coords
        assert 0<=x<X<=144 and 0<=y<Y<=120
        box=np.array(coords)
        plane=planes[int(z)]
        assert all(iou(b,box)<=.85 for b in plane),'duplicate'
        plane.append(box)
        path=paths.setdefault(int(oid),{})
        assert not path or z==max(path)+1
        path[int(z)]=box
    assert all(len(path)>=2 for path in paths.values()),'singleton'
    return paths

def score(G,P,p,b):
    ge,pe=({i:envelope(t) for i,t in group.items()} for group in (G,P))
    matches={}
    for neg,i,j in sorted((-iou(a,c),i,j) for i,a in ge.items() for j,c in pe.items()):
        if neg<-.1 and i not in matches and j not in matches.values(): matches[i]=j
    loss=[[] for _ in labels]
    for i,t in G.items():
        pred=P.get(matches.get(i),{})
        prev={}
        loss[6].append(int(i not in matches))
        for z,g in sorted(t.items()):
            if z not in pred:
                loss[0].append(1)
                continue
            a=pred[z]
            inter=overlap(g,a)
            loss[0].append(1-inter/size(g))
            loss[1].append(1-inter/size(a))
            e=(a-g)*p
            center=lambda v: np.linalg.norm((v[:2]+v[2:])/2)
            loss[2].append(center(e))
            loss[3].append(np.abs(e[2:]-e[:2]).mean())
            if z-1 in prev:
                delta=e-prev[z-1]
                loss[4].append(np.abs(delta).mean())
                loss[5].append(center(delta)/(p*b))
            prev[z]=e
    reverse={j:i for i,j in matches.items()}
    for j,t in P.items():
        loss[1].extend([1]*len(t.keys()-G.get(reverse.get(j),{}).keys()))
    loss[7].append(len(P)-len(matches))
    return loss

def infer():
    start=time.monotonic()
    proc=subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py',str(tmp)],
                          cwd=tmp,start_new_session=True,stdin=subprocess.DEVNULL)
    try:
        if proc.wait(timeout=480): raise RuntimeError('inference failed')
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()
        report['inference_sec']=time.monotonic()-start

tmp=Path(sys.argv[1])
cases=[]
families={}
report=dict(cases=cases,families=families)
try:
    scans=[]
    for r in range(12):
        for k in range(8):
            truth,spacing,b,frames=generate(r,k)
            np.savez(tmp/f'{len(scans)}.npz',spacing=spacing,blur=b,**frames)
            scans.append((truth,spacing[0],b))
    infer()
    losses=[]
    for i,(truth,p,b) in enumerate(scans):
        pred=validate(np.load(tmp/f'p{i}.npy',allow_pickle=False))
        losses.append(score(truth,pred,p,b))
    for r,name in enumerate(names+['pooled']):
        group=losses if r==12 else losses[8*r:8*r+8]
        ceilings=limits[int(r==12)]+[.05*6*len(group)]*2
        for m,label in enumerate(labels):
            values=[v for scan in group for v in scan[m]]
            value=sum(values) if m>=6 else (float(np.mean(values)) if values else None)
            cases.append({'family':name,'name':label,'value':value,'limit':ceilings[m],
                          'pass':value is not None and value<=ceilings[m]})
        families[name]=sum(c['pass'] for c in cases[-8:])
except Exception as exc:
    traceback.print_exc()
    cases.append({'family':'runtime','name':str(exc),'pass':False})
    families['runtime']=0
passed=sum(c['pass'] for c in cases)
report['counts']={'total':len(cases),'pass':passed,'fail':len(cases)-passed}
Path('results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
Path('reward.txt').write_text('1.0\n' if passed==len(cases)==104 else '0.0\n')
print(report['counts'],families)
