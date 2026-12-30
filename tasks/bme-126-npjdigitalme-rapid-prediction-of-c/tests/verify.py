import hashlib,json,os,signal,shutil,stat,subprocess,sys,time,zipfile,traceback
from pathlib import Path
sys.path.insert(0,'/tests')
from phantom import Tissue,generate,np
base=Path(sys.argv[1])
work=base/'work'
rows=[]
families={}
def record(name,ok,**kw):
    rows.append(dict(name=name,passed=bool(ok),**kw))
    f=families.setdefault(name,{'pass':0,'fail':0})
    f['pass' if ok else 'fail']+=1

def require(value,label):
    if not value: raise ValueError(label)

def memory(pid):
    cg=Path('/sys/fs/cgroup')
    if (cg/'memory.current').exists():
        stats=dict(s.split() for s in (cg/'memory.stat').read_text().splitlines())
        return int((cg/'memory.current').read_text())-int(stats['inactive_file'])
    return sum(int(Path(f'/proc/{q}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
               for q in [os.getpid(),pid] if Path(f'/proc/{q}/statm').exists())

def prepare():
    base.chmod(0o711)
    for d in ['in','out','work']: (base/d).mkdir(mode=0o755)
    os.chown(base/'out',65534,65534)
    root=Path('/workspace')
    for f in root.rglob('*'):
        rel=f.relative_to(root)
        if set(rel.parts)&{'.git','.hg','.svn','__pycache__'} or f.suffix in ('.pyc','.pyo'):continue
        dest=work/rel
        if f.is_symlink():
            if f.resolve().is_relative_to(root):
                dest.symlink_to(work/f.resolve().relative_to(root))
        elif f.is_dir(): dest.mkdir(exist_ok=True)
        elif f.is_file(): shutil.copy(f,dest)
    for f in [work,*work.rglob('*')]: os.lchown(f,65534,65534)
    for name,h in [('predict','184d3847c8860d9f9f7f34d2ce980893fb011b1b189cd3efb71bf89a086f9615'),
                   ('integral_transform','057f485aec5c954d65ccea86e72bd84da5fcfa6458370449378d73956985660a')]:
        raw=(work/(name+'.py')).read_bytes()
        require(hashlib.sha256(raw[:raw.index(b'# EDIT BELOW\n')+13]).hexdigest()==h,'prefix '+name)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])

def run():
    start=time.monotonic()
    peak=0
    proc=subprocess.Popen([sys.executable,'-IB','-c',Path('/tests/worker.py').read_text()],
        user=65534,group=65534,extra_groups=[],cwd=work,start_new_session=True,
        env=dict(os.environ,HOME=str(work)),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
    try:
        while proc.poll() is None:
            peak=max(peak,memory(proc.pid))
            require(peak<3*1024**3,'memory')
            require(time.monotonic()-start<540,'timeout')
            time.sleep(.08)
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()
    record('worker',proc.returncode==0,seconds=time.monotonic()-start,bytes=peak,exit=proc.returncode)

def read(i,c):
    file=base/'out'/f'{i}.npz'
    st=file.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_size<=5000000,'size')
    l,n,m=len(c['leads']),len(c['xyz']),len(c['contacts'])
    shapes=dict(coeff=(len(c['edges']),6),focus=(),lead=(),maps=(l+1,n),picks=(m,3),
                d=(6,),recovery=(6,),offset=(m,),skew=(6,8),program=(l,))
    result={}
    with zipfile.ZipFile(file) as arc:
        require(len(arc.infolist())==len(shapes),'keys')
        for key,shape in shapes.items():
            with arc.open(key+'.npy') as src:
                require(np.lib.format.read_magic(src)==(1,0),'format')
                size,order,dtype=np.lib.format.read_array_header_1_0(src)
                require(size==shape and dtype.kind in 'iuf' and np.prod(size)<=150000,key)
                a=np.frombuffer(src.read(5000001),dtype).reshape(shape,order='F' if order else 'C')
                require(np.isfinite(a).all(),key)
                if key in ('focus','lead','picks','program'): require(np.all(a==np.floor(a)),key)
                result[key]=a
    return result

caps=np.array([2.40,.245,.61,4.90])
pool=np.array([.98,.132,.48,3.40,1.43])
names=['conduction','recovery','timing','deflections','gain']
def score(i,c,t):
    f,d,g,W,a,S,y=t
    o=read(i,c)
    def check(name,ok,**data): record(name,ok,heart=i,regime=i%4,**data)
    D,G,k,s=o['d'],o['recovery'],o['program'],o['skew']
    require(((D>=.1)&(D<=2)).all() and ((G>=0)&(G<=.8)).all(),'bounds')
    require(np.isin(o['picks'],[-1,0,1,2]).all(),'ranks')
    check('banks',np.max(abs(s.sum(1)))<=1e-7)
    p=Tissue(c)
    check('projection',np.max(abs(p.A-o['coeff']))<=1e-7)
    check('focus',o['focus']==f)
    require(o['focus']==f and o['lead'] in c['leads'],'sites')
    require(all(v in valid for v,valid in zip(k,p.valid)),'energy')
    check('energy',True)
    ids=np.arange(len(k)),k.astype(int)
    j=int(np.flatnonzero(c['leads']==o['lead'])[0])
    def replay(d,g):
        root,risk,fields=p.set(d,g).plans(f)
        return np.vstack([root]+[fields[x] for x in zip(*ids)]),risk
    U,risk=replay(d,g)
    V,pred=replay(D,G)
    err=float(np.max(abs(V-o['maps'])))
    check('propagation',err<=1e-5,error=err)
    check('programs',np.max(pred[ids]-pred.min(1))<=1e-5)
    check('selection',pred[ids][j]-pred.min()<=1e-5)
    regret=float(risk[ids][j]-risk.min())
    check('regret',regret<=.45,value=regret)
    def rms(x):return np.sqrt(np.mean(np.square(x.astype(float))))
    gain=100*rms(G-g)
    return [max(100*rms(np.log(D/d)),600*abs(o['maps']-U).sum()/U.sum()),
            max(rms(np.array(list(p.rapid()))-W),.05*gain),
            max(rms(o['offset']-a),2*rms(s-S)),100*np.mean(o['picks']!=y),gain]

def main():
    prepare()
    hearts=[generate(i) for i in range(40)]
    for i,(c,t) in enumerate(hearts): np.savez(base/'in'/f'{i}.npz',**c)
    run()
    metrics=np.full((40,5),np.inf)
    for i,(c,t) in enumerate(hearts):
        try:
            metrics[i]=score(i,c,t)
            record('heart',True,heart=i,metrics=metrics[i].tolist())
        except Exception as e:
            record('heart',False,heart=i,error=str(e)[:150])
    def limits(prefix,values,ceilings):
        for key,v,h in zip(names,values,ceilings):
            record(prefix+key,v<=h,value=float(v) if np.isfinite(v) else None,cap=float(h))
    for z in range(4):limits(f'regime{z}/',metrics[z::4].max(0),caps)
    limits('pooled/',metrics.mean(0),pool)
try: main()
except Exception as e:
    traceback.print_exc()
    record('execution',False,error=str(e)[:200])
passed=sum(x['passed'] for x in rows)
Path('results.json').write_text(json.dumps(dict(counts={'total':len(rows),'pass':passed,'fail':len(rows)-passed},
    families=families,cases=rows),allow_nan=False,indent=2))
if passed==len(rows): Path('reward.txt').write_text('1.0\n')
