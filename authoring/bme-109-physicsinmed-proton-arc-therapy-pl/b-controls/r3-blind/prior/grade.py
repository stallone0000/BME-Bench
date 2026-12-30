import json, math, os, pickle, signal, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import motion
from phantoms import generate, regimes

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def replay(c,o):
    require(type(o)==dict and set(o)=={'choice','trim','speed'} and
            all(type(v)==list and all(type(x)==int for x in v) for v in o.values())
            and len(json.dumps(o).encode())<=32768,'schema')
    s=len(c['windows'])
    require(len(o['choice'])==s,'sector count')
    angles=[]; ranges=[]; switches=[]
    for opts,j in zip(c['windows'],o['choice']):
        require(0<=j<len(opts),'catalogue index')
        start,nom=opts[j]
        prev=None
        for h,value in enumerate(nom):
            k=len(angles)
            trim=o['trim'][k]
            require(-4<=trim<=4,'trim')
            delivered=int(value)+trim
            require(delivered>0,'nonpositive range')
            if h:
                require(abs(trim-prev)<=1 and delivered<ranges[-1],'slew or descent')
                switches.append(c['down'])
            elif k:
                require(delivered>ranges[-1],'reset')
                switches.append(c['up'])
            angles.append(start+h)
            ranges.append(delivered)
            prev=trim
    v=o['speed']
    require(len(v)==len(o['trim'])==len(angles) and v[0]==v[-1]==0 and
            all(0<=x<c['levels'] for x in v),'speed or length')
    grid=motion.linspace(0,c['machine']['v_max'],c['levels'])
    irr=(.005*c['mu']+.002*(c['spots']-1)).tolist()
    times=[irr[a] for a in angles]
    dist=[(b-a)*c['pitch'] for a,b in zip(angles,angles[1:])]
    args=(times,switches,dist,c['window'])
    target=motion.fastest(*args,c['machine'],c['levels'])[0]
    C=np.zeros((3,c['wet'].shape[-1]))
    B=np.zeros_like(C)
    t=0.
    for k,a in enumerate(angles):
        if k:
            step=motion.calc_time_between_segments(*args,k,grid[v[k-1]],grid[v[k]],c['machine'])
            require(math.isfinite(step) and step-times[k-1]>=switches[k-1]-1e-7,'transfer')
            t+=step
        p=math.floor(8*((t+times[k]/2)/c['period']+c['phase0']))%8
        w=c['wet'][:,p,a]
        q=c['obstruction'][p,a]
        hit=(ranges[k]-c['band']<w)&(w<ranges[k])
        C+=hit*(1-q)
        B+=hit*(q*q)
    T=t+times[-1]
    require(abs(T-target)<=1e-6,'minimum time')
    losses=np.array([np.mean(np.maximum(0,c['goal']-1-C)**2),
                     np.mean(np.maximum(0,C-c['goal']-1)**2),B.mean(),
                     T-((s-1)*c['up']+s*(7*min(irr)+6*c['down']))])
    return dict(seconds=T,minimum=float(C.min()),loss=losses.tolist(),
                ratios=(losses/c['limits']).tolist(),limits=c['limits'])

def rss(group):
    total=0
    for entry in Path('/proc').glob('[0-9]*'):
        try:
            if os.getpgid(int(entry.name)) in (group,os.getpgrp()):
                total+=int((entry/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError,ValueError):
            pass
    return total

def invoke(c,folder,deadline,row):
    answer=folder/'answer'
    answer.unlink(missing_ok=True)
    with (folder/'input').open('w+b') as inp:
        pickle.dump(c,inp,protocol=5)
        inp.seek(0)
        proc=subprocess.Popen([sys.executable,'-IB','/tests/invoke.py',str(answer)],
            cwd='/workspace',stdin=inp,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
            start_new_session=True)
        try:
            while proc.poll() is None:
                row['peak_bytes']=max(row.get('peak_bytes',0),rss(proc.pid))
                require(row['peak_bytes']<=3*1024**3,'memory')
                require(time.monotonic()<deadline,'timeout')
                time.sleep(.04)
            require(proc.returncode==0,'candidate exit '+str(proc.returncode))
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    require(answer.is_file() and answer.stat().st_size<=32768,'missing or oversized output')
    return json.loads(answer.read_bytes())

def main():
    deadline=time.monotonic()+585
    prefix=Path('motion.py').read_bytes()
    rows=[]
    names=['cold','hot','burden','excess']
    for i,(name,*_) in enumerate(regimes):
        row={'family':name,'errors':[]}
        rows.append(row)
        start=time.monotonic()
        try:
            require(start<deadline,'timeout')
            require(Path('/workspace/trajectory.py').read_bytes().startswith(prefix),'library integrity')
            c=generate(i)
            row.update(replay(c,invoke(c,Path(sys.argv[1]),deadline,row)))
            if row['minimum']<c['floor']:
                row['errors'].append('floor')
            row['errors'].extend(n for n,r in zip(names,row['ratios']) if r>1)
        except Exception as e:
            row['errors'].append(str(e)[:180] or type(e).__name__)
        row['runtime']=time.monotonic()-start
        print(row,flush=True)
    means=None
    if all('ratios' in r for r in rows):
        means=np.mean([r['ratios'] for r in rows],axis=0).tolist()
        for n,x in zip(names,means):
            if x>.94:
                for r in rows:
                    if r['ratios'][names.index(n)]>.94:
                        r['errors'].append('mean '+n)
    passed=sum(not r['errors'] for r in rows)
    out=Path('/logs/verifier')
    result=dict(counts={'total':len(rows),'pass':passed,'fail':len(rows)-passed},
                means=means,families={r['family']:int(not r['errors']) for r in rows},cases=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (out/'reward.txt').write_text('1.0\n' if passed==len(rows) else '0.0\n')
if __name__=='__main__':
    main()
