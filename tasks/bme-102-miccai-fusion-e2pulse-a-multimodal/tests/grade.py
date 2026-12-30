import ast, hashlib, io, json, os, signal, subprocess, sys, time, traceback
from pathlib import Path
tests=Path('/tests')
ref=Path('/opt/decoder')
work=Path('/workspace')
sys.path[:0]=[str(tests),str(ref)]
from acquire import acquire, seeds
from metrics import np,score,axes,limits
import decode

def check_files():
    for line in (tests/'manifest').read_text().splitlines():
        digest,name=line.split()
        data=(ref/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest
        source=(work/name).read_bytes()
        if name.endswith(('model_handler.py','data_loader.py')):
            actual=ast.parse(source).body
            for cls in ast.parse(data).body:
                if not isinstance(cls,ast.ClassDef):
                    continue
                match,=[x for x in actual if isinstance(x,ast.ClassDef) and x.name==cls.name]
                assert ast.dump(ast.Module(body=match.bases,type_ignores=[]))==ast.dump(ast.Module(body=cls.bases,type_ignores=[]))
                for method in cls.body:
                    if isinstance(method,ast.FunctionDef):
                        obj,=[x for x in match.body if getattr(x,'name',None)==method.name]
                        if method.name in ('condition','demix'):
                            assert isinstance(obj,ast.FunctionDef)
                        else:
                            assert ast.dump(obj)==ast.dump(method)
        else:
            assert source==data

def run(records):
    global peak
    buf=io.BytesIO()
    for record in records+[records[13]]:
        f=io.BytesIO()
        np.savez(f,**record)
        buf.write(f.tell().to_bytes(4,'little')+f.getvalue())
    root=Path(sys.argv[1])
    (root/'in').write_bytes(buf.getvalue())
    frame=np.dtype([('error','S64'),('values','<f8',1925)])
    size=frame.itemsize*(len(records)+1)
    with (root/'in').open('rb') as inp,(root/'out').open('wb') as out:
        start=time.monotonic()
        p=subprocess.Popen([sys.executable,'-IB','-c',(tests/'worker.py').read_text()],
            stdin=inp,stdout=out,cwd=work,start_new_session=True,user=65534,group=65534,
            extra_groups=[],env=dict(PATH='/usr/bin:/bin',HOME='/nonexistent',OMP_NUM_THREADS='1',
                                      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        try:
            while p.poll() is None:
                if time.monotonic()-start>570:
                    raise TimeoutError('execution limit')
                if out.tell()>size:
                    raise ValueError('excess stdout')
                rss=0
                for proc in Path('/proc').glob('[0-9]*'):
                    try:
                        if os.getpgid(int(proc.name))==p.pid:
                            rss+=int((proc/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                    except (ProcessLookupError,FileNotFoundError):
                        pass
                peak=max(peak,rss)
                if peak>3*1024**3:
                    raise MemoryError('RSS')
                time.sleep(.04)
            if p.returncode or out.tell()!=size:
                raise RuntimeError(f'worker exit {p.returncode}, bytes {out.tell()}')
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
    return np.fromfile(root/'out',dtype=frame)

cases=[]
traversal={}
peak=0
def add(family,name,ok,**kw):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**kw))

def grade():
    check_files()
    add('interface','protected sources',True)
    items=[(name,s) for name in seeds for s in seeds[name]]
    records,truth=zip(*(acquire(*pair) for pair in items))
    frames=run(list(records))
    values=frames['values']
    failures=[msg.decode('ascii','replace') for msg in frames['error']]
    for i,row in enumerate(values):
        if not failures[i] and (not np.isfinite(row).all() or abs(row[-5:]).max()>5):
            failures[i]='invalid values'
    traversal.update(records=len(frames)-1,missing=sum(map(bool,failures[:-1])),
                     replay_seed=items[13][1],replay_attempted=True,
                     replay_error=failures[-1] or None)
    replay_ok=not (failures[13] or failures[-1]) and np.array_equal(values[13],values[-1])
    add('interface','replay',replay_ok)
    net=decode.load()
    errors=[]
    for (name,s),target,row,failure in zip(items,truth,values,failures):
        try:
            if failure:
                raise ValueError(failure)
            e,r,d=np.split(row,[960,1920])
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                p=decode.decode(net,e,r)
                if not np.isfinite(p).all():
                    raise ValueError('invalid pulse')
                err,bounds=score(*target,p,e,r,d)
                if not np.isfinite(err).all():
                    raise ValueError('invalid score')
            add(name,str(s),all(x<=y for x,y in zip(bounds,[3.10,.71,1])),bounds=bounds,errors=err.tolist())
            errors.append(err)
        except Exception as exc:
            add(name,str(s),False,error=str(exc))
            errors.append(np.full(6,np.nan))
    errors=np.array(errors)
    for i,name in enumerate([*seeds,'pooled']):
        group=errors if name=='pooled' else errors[i*5:i*5+5]
        missing=int(np.isnan(group).any(axis=1).sum())
        means=group.mean(0)
        for axis,value,limit in zip(axes,means,limits[int(name!='pooled')]):
            if missing:
                add(name,axis,False,value=None,limit=float(limit),missing_records=missing,
                    error='metric unavailable')
            else:
                add(name,axis,value<=limit,value=float(value),limit=float(limit))

try:
    grade()
except Exception as exc:
    traceback.print_exc()
    add('interface','execution',False,error=repr(exc))
families={}
for c in cases:
    f=families.setdefault(c['family'],dict(total=0,passed=0))
    f['total']+=1
    f['passed']+=int(c['pass'])
n=len(cases)
k=sum(c['pass'] for c in cases)
Path('results.json').write_text(json.dumps(dict(counts={'total':n,'pass':k,'fail':n-k},
    families=families,cases=cases,traversal=traversal,peak_rss_bytes=peak),allow_nan=False,indent=2))
Path('reward.txt').write_text('1.0\n' if n==k==140 else '0.0\n')
