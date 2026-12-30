import json, os, sys, time, pickle, subprocess, resource, signal
from pathlib import Path
import numpy as np
from phantom import SPEC, make

logs = Path('/logs/verifier')
names = ['missed_area','excess_area','center','diameter','change','miss','fp']
def measure(a):
    return np.prod(a[len(a)//2:]-a[:len(a)//2])
def intersection(a,b):
    h = len(a)//2
    return np.maximum(0,np.minimum(a[h:],b[h:])-np.maximum(a[:h],b[:h])).prod()
def iou(a,b):
    i = intersection(a,b)
    return i/(measure(a)+measure(b)-i)
def extent(track):
    b = np.stack(list(track.values()))
    return np.r_[b[:,:2].min(0),min(track),b[:,2:].max(0),max(track)+1]

def score(gt,rows,p):
    pred,planes = {},{}
    for oid,z,*box in rows:
        b = np.array(box,float)
        x,y,X,Y = b
        if not (oid>0 and int(oid)==oid and 0<=z<18 and int(z)==z and 0<=x<X<=144 and 0<=y<Y<=120):
            raise ValueError('final bounds')
        track = pred.setdefault(oid,{})
        if track and z!=max(track)+1:
            raise ValueError('support')
        track[z] = b
        others = planes.setdefault(z,[])
        if any(iou(b,a)>.85 for a in others):
            raise ValueError('overlap')
        others.append(b)
    if any(len(t)<2 for t in pred.values()):
        raise ValueError('singleton')
    g,h = [{i:extent(t) for i,t in d.items()} for d in (gt,pred)]
    pairs = sorted((-iou(a,b),i,j) for i,a in g.items() for j,b in h.items())
    used,matched = set(),{}
    for neg,i,j in pairs:
        if neg<-.1 and i not in matched and j not in used:
            matched[i]=j
            used.add(j)
    m = len(matched)
    ng,npred = [sum(map(len,d.values())) for d in (gt,pred)]
    losses = [[],[],[],[],[]]
    for i,j in matched.items():
        previous = None
        for z in sorted(gt[i].keys() & pred[j].keys()):
            a,b = gt[i][z],pred[j][z]
            inter = intersection(a,b)
            e = (b-a)*p
            losses[0].append(1-inter/measure(a))
            losses[1].append(1-inter/measure(b))
            losses[2].append(np.linalg.norm((e[:2]+e[2:])/2))
            losses[3].append(abs(e[2:]-e[:2]).mean())
            if previous is not None:
                losses[4].append(abs(e-previous).mean())
            previous = e
    common = len(losses[0])
    losses[0] += [1.]*(ng-common)
    losses[1] += [1.]*(npred-common)
    return np.array([[sum(l),len(l)] for l in losses]+[[len(gt)-m,len(gt)],[len(pred)-m,len(gt)]],float)

def evaluate(stats,j):
    v = [float(x/y) if y else None for x,y in stats]
    caps = [.0432,.0385,.129,.183,.112,.05,.05]
    if j>=0:
        caps[:5] = [(.131-v[1])/1.25 if v[1]!=None else None,(.131-v[0])/1.25 if v[0]!=None else None,
                    .112 if j<5 else .192,.278,.106 if j<5 else .177]
    fail = [key for key,x,c in zip(names,v,caps) if x is None or c is None or x>c]
    return dict(values=dict(zip(names,v)),limits=dict(zip(names,caps)),failed=fail,passed=not fail)

def main(tmp):
    annotations = []
    with (tmp/'input').open('wb') as f:
        for j in range(12):
            for k in range(8):
                inputs,gt = make(j,k)
                pickle.dump(inputs,f,protocol=5)
                annotations.append((gt,inputs[1][0]))
    start = time.monotonic()
    with (tmp/'input').open('rb') as f:
        proc = subprocess.Popen([sys.executable,'-I','-B','/tests/runner.py',tmp/'output'],stdin=f,start_new_session=True)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>480:
                    raise TimeoutError('inference')
                try:
                    rss = (Path('/proc')/str(proc.pid)/'status').read_text().split('VmHWM:')
                    if len(rss)>1 and int(rss[1].split()[0])>=3*1024**2:
                        raise MemoryError('inference')
                except (FileNotFoundError,ProcessLookupError):
                    pass
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
    elapsed = time.monotonic()-start
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if proc.returncode or peak>=3*1024**2 or elapsed>480:
        raise RuntimeError((proc.returncode,peak,elapsed))
    cases,families,allstats = [],{},[]
    with (tmp/'output').open() as f:
        for i,(gt,p) in enumerate(annotations):
            stat = score(gt,json.loads(next(f)),p)
            allstats.append(stat)
            cases.append(dict(family=list(SPEC)[i//8],index=i%8,passed=True,observations=stat.tolist()))
        if f.read(1):
            raise ValueError('extra results')
    for j,name in enumerate(SPEC):
        families[name] = evaluate(np.sum(allstats[8*j:8*j+8],axis=0),j)
    families['pooled'] = evaluate(np.sum(allstats,axis=0),-1)
    for case in cases:
        case['passed'] = families[case['family']]['passed'] and families['pooled']['passed']
    passed = sum(c['passed'] for c in cases)
    result = dict(counts={'total':96,'pass':passed,'fail':96-passed},cases=cases,families=families,
                  inference_sec=elapsed,peak_kib=peak)
    (logs/'results.json').write_text(json.dumps(result,allow_nan=False))
    if passed==96:
        (logs/'reward.txt').write_text('1.0\n')
if __name__=='__main__':
    main(Path(sys.argv[1]))
