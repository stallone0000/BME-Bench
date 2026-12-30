import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from scipy.signal import butter,sosfiltfilt
from captures import profiles,capture

labels = ['Wave','Burst','Motion','Rate','Change']
local = np.array([0.111, 0.146, 0.025, 0.19, 0.274])
pooled = np.array([0.08, 0.1, 0.01615, 0.114, 0.164])
work = Path(sys.argv[1])
workers = []
def stage(name,uid):
    proc = subprocess.Popen([sys.executable,'-IB','-c',Path('/tests/worker.py').read_text(),name],
        cwd=work, user=uid,group=uid,extra_groups=[],start_new_session=False,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    workers.append(proc)
    def call(fs,*args):
        proc.stdin.write(f'{fs}\n'.encode())
        for a in args:
            buf = __import__("io").BytesIO()
            np.save(buf,a,allow_pickle=False)
            proc.stdin.write(buf.tell().to_bytes(8,"little"))
            proc.stdin.write(buf.getbuffer())
        proc.stdin.flush()
        if proc.stdout.read(6)!=b'RESULT':
            raise ValueError(name+' failed or used stdout')
        n = 60*fs if name=='optical' else 27
        a = np.frombuffer(proc.stdout.read(n*8),dtype='<f8',count=n)
        if not np.isfinite(a).all():
            raise ValueError('nonfinite '+name)
        return a.copy()
    return call

def standard(a):
    s = a.std(axis=0)
    if not (np.isfinite(s)&(s>0)).all():
        raise ValueError('invalid variance')
    return (a-a.mean(axis=0))/s

def score(fs,bvp,ref,imu,d):
    crop = slice(3*fs,57*fs)
    sos = butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos')
    e = standard(bvp[crop])-standard(sosfiltfilt(sos,ref)[crop])
    axes = sosfiltfilt(sos,imu,axis=0)
    motion = max(abs((standard(np.roll(axes,k,axis=0)[crop])*e[:,None]).mean(0)).max()
                 for k in range(-(fs//5),fs//5+1))
    return np.array([np.sqrt(np.mean(e**2)),np.percentile(np.sqrt(np.mean(e.reshape(18,-1)**2,1)),90),
                     motion,abs(d).mean(),abs(np.diff(d)).mean()])

cases = []
families = {}
def check(name,ok,**fields):
    cases.append(dict(name=name,passed=bool(ok),**fields))
def assess(name,values,limits):
    families[name] = dict(zip(labels,values.tolist()))
    for key,v,b in zip(labels,values,limits):
        check(name+'/'+key,v<=b,value=float(v),limit=float(b))

def main():
    for file,digest in [('sensor.py','d39c437b46efd111a51a7c046a4e82549cd6de2b6aeb877d917ea07b89098393'),
                        ('model.py','fa0374c2dc44704687de28d381a4368e8b5d82c0252293367e5983f4650da405'),
                        ('post_process.py','e501fbbeab1b7459cbc688cee751a2f3a47792fd893bb0dc05c916d0c6671c5b')]:
        src = Path('/workspace')/file
        if src.is_symlink() or not src.is_file():
            raise ValueError(file+' must be regular')
        data = src.read_bytes()
        if (hashlib.sha256(data).hexdigest()==digest)!=(file=='sensor.py'):
            raise ValueError(file+' failed submission boundary')
        (work/file).write_bytes(data)
    os.chmod(work,0o755)
    sys.path.append(str(work))
    import sensor
    sensor.torch.set_num_threads(1)
    forward,track = stage('optical',60021),stage('rate',60022)
    def evaluate(name,j):
        video,imu,fs,ref,rates = capture(name,j)
        delta = forward(fs,*sensor.acquire(video,imu),imu)
        if delta[-1]!=0:
            raise ValueError('terminal')
        bvp = sensor.integrate(delta,fs)
        if not np.isfinite(bvp).all():
            raise ValueError('integration')
        reported = track(fs,bvp)
        if not ((reported>=40)&(reported<=170)).all():
            raise ValueError('rate range')
        return delta,reported,score(fs,bvp,ref,imu,reported-rates)
    means = []
    repeats = {}
    for name in profiles:
        rows = []
        for j in range(8):
            delta,reported,row = evaluate(name,j)
            if name=='rest' and j<2:
                repeats[j] = delta,reported
            rows.append(row)
            check(f'{name}/{j}',True,metrics=row.tolist())
        means.append(np.mean(rows,0))
        assess(name,means[-1],local)
    assess('pooled',np.mean(means,0),pooled)
    for j,(delta,reported) in repeats.items():
        a,b,_ = evaluate('rest',j)
        check(f'replay/{j}',np.array_equal(delta,a) and np.array_equal(reported,b))
    for proc in workers:
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('worker exit')
    check('pipeline',True)

try:
    main()
except Exception as exc:
    check('pipeline',False,error=str(exc)[:200])
finally:
    for proc in workers:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    passed = sum(c['passed'] for c in cases)
    out = dict(counts=dict(total=len(cases),**{'pass':passed,'fail':len(cases)-passed}),families=families,cases=cases)
    Path('/logs/verifier/results.json').write_text(json.dumps(out,allow_nan=False))
    if passed==164 and len(cases)==164:
        Path('/logs/verifier/reward.txt').write_text('1.0\n')
