import json,os,sys,tempfile,subprocess,time,resource,shutil
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,'/tests')
from phantom import panel,REGIMES

LIMIT=[0.0187,0.05625,0.0301,0.155,0.133]
WORST=[0.0206,0.109,0.054,0.267,0.240]
NAMES=['spot','identity','family','phantom','representative']

def assess(x,y,spots,pred):
    n=len(x)
    assert type(pred)==list and len(pred)<=n
    def rank(j):
        blocks=x[j][1]
        return len(blocks),blocks[-1][1]-blocks[0][0],-j
    groups=defaultdict(list)
    for j,t in enumerate(y):
        groups[t].append(j)
    correct={(key,max(js,key=rank)) for key,js in groups.items()}
    out=[None]*n
    labels=set()
    chosen=set()
    for rep,(b,u),ids in pred:
        assert type(rep)==int and 0<=rep<n and type(ids)==list and ids
        assert type(b)==str and b in spots
        assert type(u)==str and len(u)==9 and set(u)<=set('ACGT') and 'T' not in u[7:]
        key=(x[rep][0],b,u)
        assert key not in labels
        labels.add(key)
        for j in ids:
            assert type(j)==int and 0<=j<n and x[j][0]==key[0] and out[j] is None
            out[j]=key
        assert rep==max(ids,key=rank)
        chosen.add((key,rep))
    called=Counter(out)
    shared=Counter(zip(out,y))
    # One vote per read. Abstentions have empty predicted sets.
    overlap=sum(shared[k,t]/(called[k]+len(groups[t])-shared[k,t])
                for k,t in zip(out,y) if k)
    return [sum(not k or k[1]!=t[1] for k,t in zip(out,y))/n,
            sum(k!=t for k,t in zip(out,y))/n,
            1-overlap/n,
            len(labels-groups.keys())/len(groups),
            len(correct-chosen)/len(groups)]

def run():
    start=time.monotonic()
    scores=[]
    with tempfile.TemporaryDirectory() as tmp:
        os.chmod(tmp,0o755)
        for name in ['anchors.py','families.py','pipeline.py','worker.py']:
            shutil.copyfile('/tests/'+name,tmp+'/'+name)
        for path in Path('/workspace').iterdir():
            if path.suffix in ('.py','.so') and path.name not in ('pipeline.py','anchors.py','families.py','worker.py','smoke.py'):
                assert not path.is_symlink() and path.is_file()
                shutil.copyfile(path,tmp+'/'+path.name)
        with subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=tmp,stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,user=65534,group=65534,extra_groups=[],
                              env={'PATH':'/usr/local/bin:/usr/bin:/bin','OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TORCH_NUM_THREADS':'2'}) as p:
            try:
                for i in range(len(REGIMES)):
                    repeats=[]
                    count=0
                    for seed in (380381231, 53199503, 78035551):
                        spots,x,y=panel(i,seed)
                        count+=len(x)
                        p.stdin.write(json.dumps([spots,x],separators=(',',':')).encode()+b'\n')
                        p.stdin.flush()
                        result=json.loads(p.stdout.readline(4_000_000))
                        repeats.append(assess(x,y,spots,result))
                    scores.append([sum(v)/len(v) for v in zip(*repeats)])
                    print(i,count,*['%.6f'%v for v in scores[-1]],flush=True)
                p.stdin.close()
                assert p.wait(timeout=8)==0
            finally:
                if p.poll() is None:
                    p.kill()
    avg=[sum(v)/len(v) for v in zip(*scores)]
    avg[0]=sum(sorted((row[0] for row in scores),reverse=True)[:2])/2
    print('aggregate',*['%.8f'%v for v in avg])
    print('max',*[max(v) for v in zip(*scores)])
    print('seconds',time.monotonic()-start,'KiB',*[resource.getrusage(k).ru_maxrss for k in (0,-1)])
    return all(v<=t for row in scores for v,t in zip(row,WORST)) and all(v<=t for v,t in zip(avg,LIMIT))
if __name__=='__main__':
    if run():
        Path('/logs/verifier/reward.txt').write_text('1.0\n')
