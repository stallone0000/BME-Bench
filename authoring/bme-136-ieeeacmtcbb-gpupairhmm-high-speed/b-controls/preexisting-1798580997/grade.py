import hashlib, json, os, re, signal, stat, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from workloads import generate, NAMES

work = Path(sys.argv[1])
logs = Path('/logs/verifier')
cases, families = [], {}
start = time.monotonic()

def check(name, ok, **extra):
    cases.append(dict(name=name, **{'pass':ok}, **extra))

def stage():
    for name,digest in json.loads((root/'fixed.json').read_text()).items():
        path = Path('/workspace')/name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1048576:
            raise ValueError(name)
        data = path.read_bytes()
        data.decode()
        fixed = re.sub(rb'(?ms)(^[ ]*// BEGIN EDIT\n).*?(?=^[ ]*// END EDIT$)',rb'\1',data)
        if b'\0' in data or hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError('fixed bytes '+name)
        # Block direct driver substitutions, checker access and alternate launches.
        for body in re.findall(rb'(?ms)^[ ]*// BEGIN EDIT\n(.*?)^[ ]*// END EDIT$',data):
            code = re.sub(rb'//[^\n]*|/\*.*?\*/',b' ',body.replace(b'\\\n',b''),flags=re.S)
            if re.search(rb'#\s*(?:include|define|undef|import)|<<<|/tests|/logs|\b(?:system|execve|popen|fopen|fstream|ifstream|ofstream|cudaLaunchKernel|cudaMemcpy|cudaMemcpyToSymbol|cudaMalloc|cudaFree|cudaGetDeviceProperties)\b',code):
                raise ValueError('forbidden path '+name)
        (work/name).write_bytes(data)

def execute():
    # Bound host RSS plus fixed driver buffers (two sides, 8*160
    # records each, reads, fragments, indices, edges and answers).
    peak = 0
    begin = time.monotonic()
    with (work/'device').open('wb') as err:
        p = subprocess.Popen(['./engine','panels','output'],cwd=work,
                             start_new_session=True,stdout=subprocess.DEVNULL,stderr=err)
        try:
            while p.poll() is None:
                if time.monotonic()-begin>120: raise TimeoutError('engine')
                try:
                    status = Path(f'/proc/{p.pid}/status').read_text()
                except (FileNotFoundError,ProcessLookupError):
                    continue
                for kb in re.findall(r'^VmHWM:\s+(\d+)',status,re.M):
                    peak = max(peak,int(kb)*1024)
                if peak + 16*1024**2 > 3*1024**3: raise MemoryError('engine')
                time.sleep(.02)
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
    device = (work/'device').open('rb').read(512)
    if p.returncode or not re.search(rb'CUDA device .+ SM \d+\.\d+',device):
        raise RuntimeError((p.returncode,device))
    check('cuda',True,peak_host_bytes=peak,device=device.decode(errors='replace'),
          seconds=time.monotonic()-begin)

def budgets(name,rows,ceilings):
    n,f,g,u,v,s,w = map(sum,zip(*(r[:7] for r in rows)))
    metrics = {}
    for label,x,y,cap in zip('LRBSW',(f,g,u,s,w),(n,n,v,n,f+g),ceilings):
        metrics[label] = dict(value=x/y,limit=cap/100000,**{'pass':x*100000<=cap*y})
    good = all(m['pass'] for m in metrics.values())
    families[name] = dict(metrics=metrics,**{'pass':good and all(max(r[7:])<=1 for r in rows)})
    check(name+'/budgets',good)

def run():
    stage()
    subprocess.run(['nvcc','-std=c++17','-O3','-arch=sm_121','--extended-lambda','main.cu','-o','engine'],
                   cwd=work,timeout=240,check=True)
    with (work/'panels').open('w') as stream: generate(stream)
    execute()
    subprocess.run(['g++','-std=c++17','-O3',str(root/'reference.cpp'),'-o','audit'],
                   cwd=work,timeout=60,check=True)
    result = subprocess.run(['./audit','panels','output'],cwd=work,timeout=145,
                            stdout=subprocess.PIPE,text=True,check=True)
    rows = []
    for line in result.stdout.splitlines():
        fields = line.split()
        rows.append(list(map(int,fields[:7]))+list(map(float,fields[7:])))
    if len(rows)!=60: raise ValueError('panel count')
    for idx,name in enumerate(NAMES):
        group = rows[5*idx:5*idx+5]
        for j,row in enumerate(group):
            check(name+'/'+str(j),max(row[7:])<=1,
                  tolerance_fraction=dict(zip(('left','right','log10p','mean'),row[7:])))
        budgets(name,group,(11200,11200,22400,5500,630))
    budgets('pooled',rows,(11000,11000,22000,5350,605))

try:
    run()
except Exception as e:
    check('execution',False,error=str(e)[:1024])
passed = sum(c['pass'] for c in cases)
counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
(logs/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,
                                     seconds=time.monotonic()-start),indent=2,allow_nan=False))
(logs/'reward.txt').write_text('1.0\n' if passed==len(cases) else '0.0\n')
