import io
import hashlib,json,os,sys,subprocess,threading,time
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
import score
from sessions import profiles,session

work=Path('/workspace')
if sys.argv[1]=="--fallback":
    labels=[p[0] for p in profiles]+["pooled"]
    cases=[dict(id=i,family=k,ok=False,error="execution failure or timeout") for i,k in enumerate(labels)]
    families={k:{"total":labels.count(k),"pass":0,"fail":labels.count(k)} for k in labels}
    Path("results.json").write_text(json.dumps({"counts":{"total":len(labels),"pass":0,"fail":len(labels)},"cases":cases,"families":families}))
    sys.exit()
root=Path(sys.argv[1])
root.chmod(0o711)
modules=root/'modules'
modules.mkdir(mode=0o755)
jobs=[]
rows=[]
totals=[]
peak=0

def prepare():
    for file,digest in [('utils.py','f8c82cadd8ab8862a1e8c852c4cd5ba757aee78d49e29ec4df4b687d2909ac49'),
                        ('source.json','78294c9c3853e6dc0e10166cc251275c377fa97e1d573410ae135df55d7fe06c'),
                        ('dataset.py','8bd4c846c8ac0627e98ed3dfb5bdda957d4c26f52fa1ae40affa144b84c08d4b'),
                        ('model.py','68547b08c6d69d0bf9c9d9d95116d29071b0d426c6132076f712b8be7d20a96f')]:
        path=work/file
        if path.is_symlink() or not path.is_file():
            raise ValueError(file)
        data=path.read_bytes()
        fixed=data
        if file in ('dataset.py','model.py'):
            marker=b'# EDIT BELOW\n'
            fixed=data[:data.index(marker)+len(marker)]
            (modules/file).write_bytes(data)
        if hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError('modified '+file)
        (root/file).write_bytes(fixed+b'    pass\n' if file=='model.py' else fixed)
    sys.path.insert(0,str(root))

def monitor():
    global peak
    while True:
        # Proportional resident memory includes descendants and counts shared pages once.
        used=0
        for f in Path('/proc').glob('[0-9]*/smaps_rollup'):
            try:
                used+=int(f.read_text().split('Pss:')[1].split()[0])
            except (OSError,IndexError):
                try:
                    used+=int((f.parent/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
                except (OSError,IndexError):
                    pass
        peak=max(peak,used)
        if used>3*1024**2:
            os._exit(3)
        time.sleep(.15)

def start(name,uid):
    p=subprocess.Popen([sys.executable,'-IB',str(modules/'stage.py'),str(modules),name],
        user=uid,group=uid,extra_groups=[],cwd=modules,stdin=-1,stdout=-1,
        env=dict(os.environ,HOME='/nonexistent'))
    jobs.append(p)
    return p

def call(p,shape,*args):
    for x in args:
        buf=io.BytesIO()
        np.save(buf,x,allow_pickle=False)
        p.stdin.write(buf.tell().to_bytes(8,"little"))
        p.stdin.write(buf.getbuffer())
    p.stdin.flush()
    data=p.stdout.read(int(np.prod(shape))*4)
    a=np.frombuffer(data,np.float32).reshape(shape).copy()
    if not np.isfinite(a).all():
        raise ValueError('nonfinite output')
    return a

def record(raw,limits):
    values=score.errors(raw)
    bad=[k for k,v,l in zip(score.names,values,limits) if v>l]
    rows.append(dict(ok=not bad,failed=bad,metrics=dict(zip(score.names,values)),sums=raw.tolist()))

def run():
    prepare()
    (modules/'stage.py').write_bytes(Path('/tests/stage.py').read_bytes())
    Path('/tests').chmod(0o700)
    score.check()
    import torch,utils
    torch.set_num_threads(1)
    net=utils.source_model()
    cal=start('dataset',61001)
    read=start('model',61002)
    for i in range(len(profiles)):
        refs,bg,geo,r,x,g=session(i)
        centers,clips,features=utils.acquire(net,torch.from_numpy(x))
        assert np.all(np.diff(centers)>0) and np.all((48<=centers)&(centers<=len(x)-48))
        assert np.array_equal(x[centers[:,None]+np.arange(-48,48)], clips)
        assert features.shape==(len(centers),48) and np.isfinite(features).all()
        w=call(cal,(6,60,16),refs,bg,geo)
        z=call(read,(len(centers),33,6),w,bg,geo,len(x),centers,clips,features)
        p=utils.decode(len(x),centers,z)
        try:
            raw=score.counts(g,p,w,r)
        except ValueError as e:
            rows.append(dict(ok=False,error=str(e)))
            continue
        totals.append(raw)
        record(raw,score.single)
    for p in jobs:
        if p.wait()!=0:
            raise RuntimeError('stage exit')
    if len(totals)==len(profiles):
        record(np.sum(totals,axis=0),score.pooled)

threading.Thread(target=monitor,daemon=True).start()
error='incomplete suite'
try:
    run()
except Exception as e:
    error=type(e).__name__+' '+str(e)[:120]
finally:
    for p in jobs:
        if p.poll() is None:
            p.kill()
        p.wait()
families={}
for i,key in enumerate([p[0] for p in profiles]+['pooled']):
    if i>=len(rows):
        rows.append(dict(ok=False,error=error))
    row=rows[i]
    row.update(id=i,family=key)
    f=families.setdefault(key,{'total':0,'pass':0,'fail':0})
    f['total']+=1
    f['pass' if row['ok'] else 'fail']+=1
passed=sum(r['ok'] for r in rows)
n=len(rows)
Path('results.json').write_text(json.dumps({'counts':{'total':n,'pass':passed,'fail':n-passed},
    'families':families,'cases':rows,'peak_kib':peak},allow_nan=False))
Path('reward.txt').write_text('1.0\n' if n==passed else '0.0\n')
