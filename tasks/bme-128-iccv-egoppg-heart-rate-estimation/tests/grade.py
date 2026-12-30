import hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from captures import REGIMES,capture,errors

root = Path(sys.argv[1])
logs = Path('/logs/verifier')
cases, families, workers = [],{},[]
peak = 0
start = time.monotonic()
def record(name,ok,**info):
    cases.append(dict(name=name,**{'pass':bool(ok)},**info))
def save():
    passed = sum(c['pass'] for c in cases)
    data = dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
                families=families,cases=cases,peak_bytes=peak,seconds=time.monotonic()-start)
    tmp = logs/'pending'
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(logs/'results.json')
def monitor():
    global peak
    while True:
        stats = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
        peak = max(peak,int(stats['anon'])+int(stats['shmem']))
        if peak>3*1024**3:
            for proc in workers:
                proc.kill()
            return
        time.sleep(.05)

def launch(stage,uid):
    dest = root/stage
    dest.mkdir(mode=0o755)
    for name in ('model.py','post_process.py','sensor.py'):
        (dest/name).write_bytes((root/name).read_bytes())
    (dest/'worker.py').write_bytes(Path('/tests/worker.py').read_bytes())
    printed = (root/(stage+".stdout")).open("wb")
    proc = subprocess.Popen([sys.executable,'-IB','worker.py',stage],cwd=dest,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,pass_fds=(printed.fileno(),),
        user=uid,group=uid,extra_groups=[],env=dict(PATH='/usr/bin:/bin',OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HOME='/nonexistent',PRINT_FD=str(printed.fileno())))
    printed.close()
    workers.append(proc)
    return proc

def call(proc,fs,size,*args):
    proc.stdin.write(bytes([fs]))
    for arr in args:
        proc.stdin.write(arr.tobytes())
    proc.stdin.flush()
    result = np.frombuffer(proc.stdout.read(size*8),dtype='d')
    if len(result)!=size or not np.isfinite(result).all():
        raise ValueError('invalid or incomplete output')
    return result

def run():
    hashes = {'model.py':'fa0374c2dc44704687de28d381a4368e8b5d82c0252293367e5983f4650da405',
              'post_process.py':'e501fbbeab1b7459cbc688cee751a2f3a47792fd893bb0dc05c916d0c6671c5b',
              'sensor.py':'d39c437b46efd111a51a7c046a4e82549cd6de2b6aeb877d917ea07b89098393'}
    for name,sha in hashes.items():
        path = Path('/workspace')/name
        ok = path.is_file() and not path.is_symlink()
        if ok:
            buf = path.read_bytes()
            ok = (hashlib.sha256(buf).hexdigest()==sha)==(name=='sensor.py')
            (root/name).write_bytes(buf)
        record(name,ok)
    if not all(c['pass'] for c in cases):
        return False
    sys.path.append(str(root))
    import sensor
    sensor.torch.set_num_threads(1)
    model = launch('model',61001)
    post = launch('post',61002)
    repeats = [(2,1),(10,6)]
    cached = {}
    scores = np.zeros((12,8,5))
    for i,(r,j) in enumerate([(r,j) for r in range(12) for j in range(8)]+repeats):
        tag = REGIMES[r]+'/'+str(j)
        video,imu,fs,pulse,bpm = capture(r,j)
        args = sensor.acquire(video,imu)
        inc = call(model,fs,60*fs,*args,imu)
        if inc[-1]!=0:
            raise ValueError('terminal increment')
        bvp = sensor.integrate(inc,fs)
        sd = bvp[3*fs:57*fs].std()
        if not (np.isfinite(bvp).all() and np.isfinite(sd) and sd>0):
            raise ValueError('invalid BVP')
        hr = call(post,fs,27,bvp)
        if min(hr)<40 or max(hr)>170:
            raise ValueError('rate bounds')
        if i>=96:
            record('repeat/'+tag, all(np.array_equal(x,y) for x,y in zip(cached[r,j],(inc,hr))))
        else:
            if (r,j) in repeats:
                cached[r,j] = inc,hr
            values = errors(bvp,hr,imu,fs,pulse,bpm)
            if not np.isfinite(values).all():
                raise ValueError('nonfinite metric')
            scores[r,j] = values
            record(tag,True,errors=values.tolist())
    for proc in workers:
        proc.stdin.close()
        if proc.wait()!=0 or proc.stdout.read(1):
            raise ValueError('worker termination')
    if any(path.stat().st_size for path in root.glob("*.stdout")):
        raise ValueError("stdout used")
    means = scores.mean(axis=1)
    for name,row in zip((*REGIMES,'pooled'),[*means,means.mean(axis=0)]):
        limits = [.08,.1,.01615,.114,.164] if name=='pooled' else [.111,.146,.025,.19,.274]
        families[name] = {}
        for metric,value,limit in zip(('Wave','Burst','Motion','Rate','Change'),row,limits):
            families[name][metric] = value
            record(name+'/'+metric,value<=limit,value=value,limit=limit)
    record('memory',peak<=3*1024**3)
    return all(c['pass'] for c in cases)

threading.Thread(target=monitor,daemon=True).start()
success = False
try:
    success = run()
except Exception as exc:
    record('execution',False,error=type(exc).__name__+' '+str(exc)[:120])
finally:
    for proc in workers:
        if proc.poll() is None:
            proc.kill()
    save()
if success:
    (logs/'reward.txt').write_text('1.0\n')
