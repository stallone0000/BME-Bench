import os,sys,json,pickle,time,subprocess,traceback
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from volumes import profiles,volume

def size(b):
    lo,hi=np.split(b,2,axis=-1)
    return np.maximum(hi-lo,0).prod(axis=-1)

def overlap(b,c):
    l,h=np.split(b,2,axis=-1)
    m,k=np.split(c,2,axis=-1)
    return np.maximum(np.minimum(h,k)-np.maximum(l,m),0).prod(axis=-1)

def iou(b,c):
    x=overlap(b,c)
    return x/(size(b)+size(c)-x)

def envelope(t):
    return np.r_[t[:,1:3].min(0),t[0,0],t[:,3:].max(0),t[-1,0]+1]

def score(g,out,p):
    if out.ndim!=2 or out.shape[1]!=6 or not np.isfinite(out).all(): raise ValueError('shape')
    pred=[]
    for oid in np.unique(out[:,0]):
        t=out[out[:,0]==oid,1:]
        if len(t)<2 or not np.all(np.diff(t[:,0])==1): raise ValueError('support')
        if (t[:,1:3]<0).any() or (t[:,3:]>[144,120]).any() or (size(t[:,1:])<=0).any(): raise ValueError('bounds')
        pred.append(t)
    for z in range(18):
        b=out[out[:,1]==z,2:]
        if len(b)>1 and np.any(np.triu(iou(b[:,None],b),1)>.85): raise ValueError('duplicate')
    pairs=[(-iou(a,b),i,j) for i,a in enumerate(map(envelope,g)) for j,b in enumerate(map(envelope,pred))]
    used=set()
    found=set()
    ng=sum(map(len,g))
    npred=sum(map(len,pred))
    sums=np.array([ng,npred,0.,0.,0.,0.,0.])
    den=np.array([ng,npred,0,0,0,len(g),len(g)])
    for cost,i,j in sorted(pairs):
        if cost>=-.1 or i in found or j in used: continue
        found.add(i)
        used.add(j)
        z,ig,ip=np.intersect1d(g[i][:,0],pred[j][:,0],return_indices=True)
        a,b=g[i][ig,1:],pred[j][ip,1:]
        inter=overlap(a,b)
        e=(b-a)*p
        sums[:2]-=[(inter/size(a)).sum(),(inter/size(b)).sum()]
        sums[2]+=np.linalg.norm((e[:,:2]+e[:,2:])/2,axis=1).sum()
        sums[3]+=abs(e[:,:2]-e[:,2:]).sum()/2
        sums[4]+=abs(np.diff(e,axis=0)).sum()/4
        den[2:5]+=[len(z),len(z),len(z)-1]
    sums[5:]=[len(g)-len(found),len(pred)-len(used)]
    return np.array([sums,den])

names='missed excess center diameter change misses fp'.split()
def check(v,i):
    x,d=v
    y=x/np.maximum(d,1)
    a,b=y[:2]
    cap=np.array([.0432,.0385,.129,.183,.112,.05,.05] if i<0 else
        [(.131-b)/1.25,(.131-a)/1.25,.112 if i<5 else .192,.278,.106 if i<5 else .177,.05,.05])
    return dict(values=dict(zip(names,y.tolist())),limits=dict(zip(names,cap.tolist())),
                denominators=d.tolist(),failed=[k for k,f in zip(names,(d==0)|(y>cap)) if f])

def run():
    truth=[]
    with open('inputs','wb') as f:
        for name in profiles:
            for j in range(8):
                inputs,g=volume(name,j)
                truth.append(g)
                pickle.dump(inputs,f,protocol=5)
    start=time.monotonic()
    with subprocess.Popen([sys.executable,'-IB','/tests/infer.py']) as proc:
        peak=0
        while proc.poll() is None:
            try:
                stat=Path('/proc/%d/status'%proc.pid).read_text()
                if 'VmHWM:' in stat: peak=max(peak,int(stat.split('VmHWM:')[1].split()[0]))
            except OSError: pass
            if peak>=3145728 or time.monotonic()-start>480:
                proc.kill()
                raise RuntimeError('memory or time limit')
            time.sleep(.05)
        if proc.returncode: raise RuntimeError('inference failed')
    report.update(seconds=time.monotonic()-start,peak_kib=peak)
    totals=[]
    for i,name in enumerate(profiles):
        vals=[]
        for j in range(i*8,i*8+8):
            try:
                v=score(truth[j],np.load(str(j)+'.npy',allow_pickle=False),profiles[name][0])
                cases[j].update(valid=True,sums=v[0].tolist(),counts=v[1].tolist())
                vals.append(v)
            except ValueError as err: cases[j]['error']=str(err)
        if len(vals)!=8:
            families[name]={'failed':['structure']}
            continue
        total=np.sum(vals,axis=0)
        totals.append(total)
        families[name]=check(total,i)
        for c in cases[i*8:i*8+8]: c['pass']=not families[name]['failed']
    if len(totals)==12:
        families['pooled']=check(np.sum(totals,axis=0),-1)
        cases[-1]['pass']=not families['pooled']['failed']

cases=[{'family':k,'volume':j,'pass':False} for k in profiles for j in range(8)]+[{'family':'pooled','pass':False}]
families={k:{'failed':['incomplete']} for k in [*profiles,'pooled']}
report=dict(cases=cases,families=families)
try: run()
except Exception as err:
    traceback.print_exc()
    report['error']=str(err)
passed=sum(c['pass'] for c in cases)
report['counts']={'total':len(cases),'pass':passed,'fail':len(cases)-passed}
logs=Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
(logs/'reward.txt').write_text('1.0\n' if passed==len(cases) else '0.0\n')
