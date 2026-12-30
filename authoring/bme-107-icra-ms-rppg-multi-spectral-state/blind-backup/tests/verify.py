import ast, hashlib, io, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
tmp = Path(sys.argv[1])
here = Path('/tests')
work = Path('/workspace')
out = Path('/logs/verifier')
sys.path[:0] = [str(tmp),str(here)]
from bench import phantom, names

replicates = 3
axes = ['pulse','increment','contrast','response','rate','change']
limits = [.0165, .032, .0288, .00405, .285, .37]
pool = [.013, .0207, .0235, .00135, .105, .141]
cases = []
peak = 0
proc = None


def record(name, passed, **info):
    cases.append(dict(name=name, **{'pass':bool(passed)}, **info))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate():
    for mod, method in [('loader','restore'),('reader','rate'),('scan',None)]:
        src = here/'stock'/(mod+'.py')
        dest = work/src.name
        shutil.copyfile(src,tmp/src.name)
        check(not dest.is_symlink(),'symlink')
        if method is None:
            check(src.read_bytes()==dest.read_bytes(),'scan changed')
            continue
        def structure(file):
            tree = ast.parse(file.read_bytes())
            owner = tree if mod=='loader' else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Reader')
            node, = [n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name==method]
            node.body = []
            return ast.dump(tree)
        check(structure(src)==structure(dest),mod+' structure')
    shutil.copyfile(work/'calibration.bin',tmp/'calibration.bin')
    check(hashlib.sha256((tmp/'calibration.bin').read_bytes()).hexdigest() ==
          '9d5f0c9946f411b1027d7b4ef3e5161258f82033e9432c67a287c2d9ca501ef5','calibration')


def monitor():
    global peak
    while proc.poll() is None:
        total = 0
        for path in Path('/proc').glob('[0-9]*/smaps_rollup'):
            try:
                if int(path.parent.name)==os.getpid() or os.getsid(int(path.parent.name))==proc.pid:
                    total += int((path.parent/'status').read_text().split('VmRSS:')[1].split()[0])
            except (OSError,IndexError):
                continue
        peak = max(total,peak)
        if peak>=3*1024**2:
            os.killpg(proc.pid,9)
            break
        time.sleep(.12)


def request(data,shape):
    buf = io.BytesIO()
    np.savez(buf,**data)
    proc.stdin.write(str(buf.tell()).encode()+b'\n'+buf.getvalue())
    proc.stdin.flush()
    raw = proc.stdout.read(int(np.prod(shape))*8)
    v = np.frombuffer(raw,'<f8').reshape(shape)
    check(np.isfinite(v).all(),'invalid values')
    return v.copy()


def errors(p,q,h,f,r,g):
    def relative(a,b):
        return np.linalg.norm(a-b)/np.linalg.norm(b)
    def center(a):
        return a-a.mean(axis=1,keepdims=True)
    u,v = h-h.mean(),f-f.mean()
    rho = u@v/max(1e-15,np.linalg.norm(u)*np.linalg.norm(v))
    d = lambda a:a[15:]-a[:-15]
    return np.array([relative(p,q),relative(np.diff(p,axis=0),np.diff(q,axis=0)),
                     relative(center(p),center(q)),1-rho,np.abs(r-g).mean(),
                     np.abs(d(r)-d(g)).mean()])


def main():
    global proc
    validate()
    record('integration',True)
    import reader
    net = reader.calibrated()
    clips = len(names)*replicates
    proc = subprocess.Popen(['/usr/bin/python3','-I','-B','-X','pycache_prefix=/dev/null','-c',
                             (here/'worker.py').read_text(),str(clips+1)], cwd=work, user=65534,group=65534,
                             extra_groups=[], start_new_session=True, env=dict(os.environ,HOME='/tmp'),
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    (tmp/'pid').write_text(str(proc.pid))
    threading.Thread(target=monitor,daemon=True).start()
    scores = np.zeros((len(names),replicates,len(axes)))
    order = list(np.random.default_rng(819).permutation(clips))
    for n,index in enumerate(order+order[:1]):
        j,r = divmod(int(index),replicates)
        s,q,g = phantom(j,r)
        p = request(s,(160,4))
        check((abs(p)<=3).all() and (p.std(0)>=1e-6).all(),'pulse bounds or variance')
        h = reader.response_of(net,s,p)
        rate = request(dict(pulse=p,response=h),(120,))
        check(((40<=rate)&(rate<=200)).all(),'rate bounds')
        if n==0:
            first = (p,rate)
        if n==clips:
            check(np.array_equal(first[0],p) and np.array_equal(first[1],rate),'nonrepeatable')
            record('repeat',True)
            break
        f = reader.response_of(net,s,q)
        e = errors(p,q,h,f,rate,g)
        check(np.isfinite(e).all(),'nonfinite score')
        scores[j,r] = e
        record(names[j]+'/'+str(r),True,errors=dict(zip(axes,e.tolist())))
    proc.stdin.close()
    check(proc.wait(timeout=15)==0 and proc.stdout.read(1)==b'','worker exit')
    for name,mean,bound in list(zip(names,scores.mean(1),[limits]*len(names)))+[('pooled',scores.mean((0,1)),pool)]:
        for axis,value,limit in zip(axes,mean.tolist(),bound):
            record(name+'/'+axis,value<=limit,value=value,limit=limit)


try:
    main()
except Exception as exc:
    record('execution',False,error=str(exc)[:300])
finally:
    if proc:
        try:
            os.killpg(proc.pid,9)
        except ProcessLookupError:
            pass
        proc.wait()
        (tmp/'pid').unlink(missing_ok=True)
    if peak:
        record('memory',peak<3*1024**2,peak_rss_kib=peak)
    families = {}
    for c in cases:
        key = c['name'].split('/')[0]
        families[key] = families.get(key,True) and c['pass']
    passed = sum(c['pass'] for c in cases)
    counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
    (tmp/'results').write_text(json.dumps(dict(counts=counts,families=families,cases=cases),allow_nan=False))
    shutil.copyfile(tmp/'results',out/'results.json')
    print(counts)
    expected = 3 + len(names)*replicates + (len(names)+1)*len(axes)
    if passed==len(cases)==expected:
        (out/'reward.txt').write_text('1.0\n')
