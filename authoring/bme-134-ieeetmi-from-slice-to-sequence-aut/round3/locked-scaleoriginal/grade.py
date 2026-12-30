from pathlib import Path
import hashlib,json,pickle,subprocess,sys,resource,time
import numpy as np
from phantom import build,names

keys='missed excess center diameter change drift'.split()
limits = [
    [.014, .0081, .032, .054, .0345, .041],
    [.0158, .0100, .0408, .0578, .038, .04895],
]
metrics = keys + ['misses', 'false_positives']
total_checks = (len(names) + 1) * len(metrics)

def measure(a,b):
    lo,hi=np.split(a,2)
    l,h=np.split(b,2)
    return np.maximum(0,np.minimum(hi,h)-np.maximum(lo,l)).prod(),(hi-lo).prod(),(h-l).prod()

def iou(a,b):
    i,x,y=measure(a,b)
    return i/(x+y-i)

def tracks(data):
    res={}
    for i,z,*b in data:
        assert i>0 and i==int(i) and 0<=z<18 and z==int(z)
        x,y,X,Y=b
        assert 0<=x<X<=144 and 0<=y<Y<=120
        path=res.setdefault(i,{})
        assert z not in path
        path[z]=np.array(b)
    for path in res.values():
        assert len(path)>=2 and max(path)-min(path)==len(path)-1
    for z in range(18):
        plane=[t[z] for t in res.values() if z in t]
        assert all(iou(a,b)<=.85 for k,a in enumerate(plane) for b in plane[:k])
    return res

def extent(path):
    xy=np.array(list(path.values()))
    return np.r_[xy[:,:2].min(0),min(path),xy[:,2:].max(0),max(path)+1]

def score(g,p,pitch,blur):
    G,P=tracks(g),tracks(p)
    pairs=sorted((-iou(extent(a),extent(b)),i,j) for i,a in G.items() for j,b in P.items())
    used=set(); taken=set(); common=0
    losses=[[] for k in keys]
    for neg,i,j in pairs:
        if neg>=-.1 or i in used or j in taken: continue
        used.add(i); taken.add(j)
        prev=None
        for z in sorted(G[i].keys() & P[j].keys()):
            common+=1
            a,b=G[i][z],P[j][z]
            inter,A,B=measure(a,b)
            e=(b-a)*pitch
            losses[0].append(1-inter/A)
            losses[1].append(1-inter/B)
            losses[2].append(np.linalg.norm((e[:2]+e[2:])/2))
            losses[3].append(np.abs(e[2:]-e[:2]).mean())
            if prev is not None:
                delta=e-prev
                losses[4].append(np.abs(delta).mean())
                losses[5].append(np.linalg.norm((delta[:2]+delta[2:])/2)/(pitch*blur))
            prev=e
    losses[0]+=[1.]*(len(g)-common)
    losses[1]+=[1.]*(len(p)-common)
    return losses,[len(G),len(G)-len(used),len(P)-len(taken)]

def run():
    work=Path('modules'); work.mkdir()
    for name,digest in zip(['decoder','evaluation_hook','box_ops'],[
        'f979edfd9724b754609b761118cbb9fa512963388643a24ebadc9a6f5a77e86b',
        'd33a4f7a49a2364b1c9eca911e25ba8a4cd45bcd5d95f679278a834bd461b637',
        '024139d767b6fedf88b4e90c1a1978fa9385c81160b0eb3dd9d597c99063b34d']):
        f=Path('/workspace')/(name+'.py')
        assert f.is_file() and not f.is_symlink()
        data=f.read_bytes()
        marker=b'# === EDIT BELOW ===\n'
        protected=data if name=='box_ops' else data[:data.index(marker)+len(marker)]
        assert hashlib.sha256(protected).hexdigest()==digest, name
        (work/f.name).write_bytes(data)
    truth=[]
    with open('inputs','wb') as stream:
        for r in range(12):
            for v in range(8):
                g,params=build(r,v)
                truth.append((g,params[1][0],params[2]))
                pickle.dump(params,stream,5)
    start=time.monotonic()
    subprocess.run([sys.executable,'-IB',str(Path(__file__).with_name('worker.py')),str(work.absolute())],check=True,timeout=480)
    results['seconds']=time.monotonic()-start
    results['peak_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    assert results['peak_kib']<3*1024**2
    with open('outputs') as stream:
        scores=[score(g,json.loads(stream.readline()),p,b) for g,p,b in truth]
        assert not stream.read()
    for k,name in enumerate(names+['pooled']):
        part=scores[k*8:k*8+8] if k<12 else scores
        total,miss,fp=map(int,np.sum([x[1] for x in part],0))
        checks={}
        for j,key in enumerate(keys):
            values=[e for ls,_ in part for e in ls[j]]
            checks[key]=(float(np.mean(values)) if values else None,limits[int(k<12)][j])
        checks.update(misses=(miss,total*.05),false_positives=(fp,total*.05))
        family={}
        for key,(value,limit) in checks.items():
            passed=value is not None and value<=limit
            family[key]=value
            cases.append(dict(family=name,metric=key,value=value,limit=limit,passed=passed))
        results['families'][name]=family

if __name__=='__main__':
    cases=[];results=dict(families={},cases=cases)
    try: run()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        results['error']=str(exc)[:500]
    while len(cases)<total_checks:
        k,j=divmod(len(cases),len(metrics))
        cases.append(dict(family=(names+['pooled'])[k],metric=metrics[j],passed=False))
    count=sum(c['passed'] for c in cases)
    results['counts']=dict(total=total_checks,**{'pass':count,'fail':total_checks-count})
    log=Path('/logs/verifier')
    (log/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    (log/'reward.txt').write_text('1.0\n' if count==total_checks and 'error' not in results else '0.0\n')
