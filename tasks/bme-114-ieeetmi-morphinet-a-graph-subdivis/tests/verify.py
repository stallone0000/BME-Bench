import hashlib, json, os, resource, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

work = Path(sys.argv[1])
logs = Path('/logs/verifier')
report = dict(families={}, cases=[])
names = ['coarse','normal','tail','strain','jerk','pump']
limits = np.array([.380,.076,.267,.0068,.120,.308])
pooled = np.array([.342,.043,.171,.00405,.081,.140])
norm = lambda x: np.linalg.norm(x,axis=-1)
rms = lambda x: np.sqrt(np.mean(x*x))


def record(name, ok, **details):
    report['cases'].append(dict(name=name, **{'pass':bool(ok)}, **details))
    report['families'][name] = bool(ok)


def physical(x, f, u):
    def area(z):
        a,b,c = (z[...,i,:] for i in f.T)
        return np.cross(b-a,c-a)
    a,b = area(x),area(x+u)
    projection = ((a*b).sum(-1)/(a*a).sum(-1)).min()
    ratio = (norm(b)/norm(a)).max()
    travel = norm(u).max()
    return [float(travel),float(projection),float(ratio)]


def score(data, v, coarse, dense, mesh):
    _,labels,low,high,_,edges = mesh
    x = data['xyz']
    bounds = [physical(x[:1558],low,coarse),physical(x,high,dense)]
    e = dense-v
    i,j = edges.T
    def lengths(y):
        return norm(y[...,i,:]-y[...,j,:])
    strain = (lengths(x+dense)-lengths(x+v))/lengths(x)
    jerk = np.diff(e,n=3,axis=0,prepend=np.zeros_like(e[:1]))
    pump = []
    for k in [0,1]:
        def volume(y):
            return ConvexHull(y[labels==k]).volume
        pump.append(100*abs(volume(x+dense[-1])-volume(x+v[-1]))/volume(x))
    return np.array([rms(norm(coarse-v[:,:1558])), rms((e*data['normal']).sum(-1)),
                     np.quantile(norm(e),.95,method='linear'), rms(strain),
                     rms(norm(jerk)),max(pump)]),bounds


def stage():
    (work/'model').mkdir()
    changed = []
    for line in Path('digests').read_text().splitlines():
        digest, name = line.split()
        path = Path('/workspace')/name
        if path.is_symlink() or not path.is_file():
            raise ValueError(name)
        shutil.copyfile(path,work/name)
        same = hashlib.sha256((work/name).read_bytes()).hexdigest()==digest
        if name in ['model/networks.py','model/mesh_operations.py']:
            changed.append(not same)
        elif not same:
            raise ValueError('fixed file changed '+name)
    record('submission',all(changed),changed=changed)
    shutil.copyfile('worker.py',work/'worker.py')
    (work/'out').mkdir()
    os.chown(work/'out',65534,65534)


def infer():
    # Measure shared pages proportionally across grader and worker process group.
    start = time.monotonic()
    peak = 0
    def restrict():
        resource.setrlimit(resource.RLIMIT_FSIZE,(2**21,2**21))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    proc = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=work,
            user=65534,group=65534,extra_groups=[],start_new_session=True,
            preexec_fn=restrict,stdout=subprocess.DEVNULL,stdin=subprocess.DEVNULL)
    try:
        while proc.poll() is None:
            usage = 0
            for path in Path('/proc').glob('[0-9]*'):
                pid = int(path.name)
                try:
                    if pid == os.getpid() or os.getpgid(pid)==proc.pid:
                        lines = (path/'smaps_rollup').read_text().splitlines()
                        usage += sum(int(l.split()[1]) for l in lines if l.startswith(('Pss:','SwapPss:')))
                except (OSError,ProcessLookupError):
                    try:
                        usage += int((path/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
                    except OSError:
                        pass
            peak = max(peak,usage)
            if peak > 3*1024**2:
                raise MemoryError('3 GiB exceeded')
            if time.monotonic()-start>500:
                raise TimeoutError('500 s exceeded')
            time.sleep(.05)
        if proc.returncode:
            raise RuntimeError(f'worker exit {proc.returncode}')
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        report.update(seconds=time.monotonic()-start,peak_kib=peak)


def main():
    stage()
    sys.path[:0] = [str(work),'/tests']
    from model.geometry import rest_mesh
    from phantom import generate, REGIMES
    mesh = rest_mesh()
    suite = []
    for i in range(len(REGIMES)):
        data, v = generate(i,mesh[0],mesh[3])
        np.savez(work/f'{i}.npz',**data)
        suite.append((data,v))
    infer()
    record('execution',True)
    values = []
    for i,name in enumerate(REGIMES):
        path = work/'out'/str(i)
        size = 21*(1558+6238)
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=size*8:
            raise ValueError('invalid result file')
        flat = np.fromfile(path,dtype='<f8',count=size)
        if not np.isfinite(flat).all():
            raise ValueError('nonfinite displacement')
        coarse,dense = (z.reshape(7,-1,3) for z in np.split(flat,[21*1558]))
        metrics,bounds = score(*suite[i],coarse,dense,mesh)
        safe = all(d<=23.5 and a>=.30 and b<=1.35 for d,a,b in bounds)
        record(name,safe and (metrics<=limits).all(),physical=bounds,
               metrics=dict(zip(names,metrics)),failed=list(np.array(names)[metrics>limits]))
        values.append(metrics)
    for key,value,limit in zip(names,np.mean(values,axis=0),pooled):
        record('mean_'+key,value<=limit,value=value,limit=limit)


try:
    main()
except Exception as exc:
    traceback.print_exc()
    record('failure',False,error=str(exc))
passed = sum(row['pass'] for row in report['cases'])
total = len(report['cases'])
report['counts'] = {'total':total,'pass':passed,'fail':total-passed}
(logs/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
(logs/'reward.txt').write_text('1.0\n' if passed==total else '0.0\n')
