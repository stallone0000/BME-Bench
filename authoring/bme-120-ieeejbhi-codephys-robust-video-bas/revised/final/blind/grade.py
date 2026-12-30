import hashlib,json,os,signal,socket,subprocess,sys,time,threading
from pathlib import Path
here = Path('/tests')
sys.path[:0] = ['/tests/fixed','/tests']
import numpy as np
import torch
from bench import instrument,WeightMapGenerator,read_map
from phantom import scene,names,metrics
torch.manual_seed(0)
torch.set_num_threads(1)
keys = 'wave slope rate representation map peak_rate amplitude change peak_map'.split()
bounds = [.9,2.45,2.,1.30]
limits = [.190,.490,.330,.200,.300]
pooled = [.130,.263,.1445,.170,.0945]
cases,families = [],{}
results = dict(cases=cases,families=families)
def add(name,ok,**extra):
    cases.append(dict(name=name,passed=bool(ok),**extra))

def integrity():
    for file in ('pulse.py','spatial.py','bench.py','calibration.npy'):
        path = Path('/workspace')/file
        if path.is_symlink() or not path.is_file():
            raise ValueError(file)
        data = path.read_bytes()
        fixed = (here/'fixed'/file).read_bytes()
        if file in ('pulse.py','spatial.py'):
            start,end = b'        # BEGIN SUBMISSION\n',b'        # END SUBMISSION\n'
            if data.count(start)!=1 or data.count(end)!=1 or not data.split(end)[0].endswith(b'\n'):
                raise ValueError(file)
            data = data.split(start)[0]+start+fixed.split(start)[1].split(end)[0]+end+data.split(end)[1]
        if hashlib.sha256(data).digest()!=hashlib.sha256(fixed).digest():
            raise ValueError(file)
    add('integrity',True)

def monitor(proc):
    while proc.poll() is None:
        total = 0
        for file in Path('/proc').glob('[0-9]*/status'):
            try:
                raw = file.read_text()
                if raw.split('Uid:')[1].split()[0]=='65534' and 'VmRSS:' in raw:
                    total += int(raw.split('VmRSS:')[1].split()[0])
            except (OSError,IndexError):
                continue
        results['peak_kib'] = max(results.get('peak_kib',0),total)
        if total>3*1024**2:
            proc.kill()
            return
        time.sleep(.05)

def run():
    integrity()
    codec,front = instrument(),WeightMapGenerator().eval()
    dataset = [scene(h,k,codec) for h in range(12) for k in range(3)]
    sock,child = socket.socketpair()
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable,'-IBc',(here/'worker.py').read_text(),str(child.fileno())],
        cwd='/workspace',pass_fds=(child.fileno(),),user=65534,group=65534,extra_groups=[],
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    child.close()
    watch = threading.Thread(target=monitor,args=(proc,),daemon=True)
    watch.start()
    answers = {}
    def remaining():
        left = 500-(time.monotonic()-start)
        if left<=0:
            raise TimeoutError
        return left
    try:
        for idx in np.random.default_rng(723).permutation(36):
            sock.settimeout(remaining())
            sock.sendall(b''.join(x.tobytes() for x in dataset[idx][0]))
            buf = bytearray()
            while len(buf)<2912:
                sock.settimeout(remaining())
                part = sock.recv(2912-len(buf))
                if not part:
                    raise ValueError('inference exited or invalid output')
                buf.extend(part)
            out = np.frombuffer(buf,'d')
            if not np.isfinite(out).all():
                raise ValueError('nonfinite')
            answers[idx] = out
        if proc.wait(timeout=remaining()) or results.get('peak_kib',0)>3*1024**2:
            raise ValueError('worker failure')
        add('inference',True)
    finally:
        results['seconds'] = time.monotonic()-start
        sock.close()
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        watch.join()
    rows = []
    for n,(args,p,G) in enumerate(dataset):
        out = answers[n]
        g = read_map(front,out[:64].reshape(8,8),args[1])
        m = metrics(codec,p,G,args[1],g,out[64:])
        rows.append(m)
        add(names[n//3]+'/'+str(n%3),np.all(m[5:]<=bounds),errors=dict(zip(keys,m)))
    for h,name in enumerate(names+['pooled']):
        group = np.array(rows[h*3:h*3+3] if h<12 else rows)
        avg = group[:,:5].mean(0)
        target = limits if h<12 else pooled
        families[name] = dict(mean=dict(zip(keys,avg)),passed=bool(np.all(avg<=target) and np.all(group[:,5:]<=bounds)))
        add(name,np.all(avg<=target),failed=[k for k,x,b in zip(keys,avg,target) if x>b])
try:
    run()
except Exception as error:
    add('failure',False,reason=type(error).__name__+' '+str(error)[:200])
passed = sum(x['passed'] for x in cases)
results['counts'] = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
logs = Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(results,allow_nan=False,indent=2))
if passed==len(cases)==51:
    (logs/'reward.txt').write_text('1.0\n')
