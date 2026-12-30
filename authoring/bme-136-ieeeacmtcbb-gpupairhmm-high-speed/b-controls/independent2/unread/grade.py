import hashlib,json,os,re,signal,stat,subprocess,time,sys
from pathlib import Path
sys.path.insert(0,'/tests')
from panels import names,generate
logs=Path('/logs/verifier')
cases=[]
families={}
def case(name,ok,**data):
    cases.append(dict(name=name,**{'pass':bool(ok)},**data))
def fixed(data):
    return hashlib.sha256(re.sub(rb'(?ms)(^ *// BEGIN EDIT\n).*?(?=^ *// END EDIT$)',rb'\1',data)).hexdigest()
def run(args,timeout,**kw):
    with subprocess.Popen(args,start_new_session=True,**kw) as p:
        try:
            stdout,stderr=p.communicate(timeout=timeout)
            if p.returncode:raise RuntimeError((args[0],p.returncode))
            return stdout
        finally:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
def metrics(reads,h,cuts):
    T=sum(len(r.split()[0]) for r in reads)
    R=len(reads)
    sides=[{s[:c] for s,c in zip(h,cuts)},{s[c:] for s,c in zip(h,cuts)}]
    f,g=[sum(map(len,x))*T for x in sides]
    idle=0
    for x in sides:
        lens=sorted(map(len,x),reverse=True)
        idle+=sum(lens[i-i%4]-v for i,v in enumerate(lens))
    return [f,g,R*sum(map(len,sides)),T*sum(abs(2*c-len(s)) for s,c in zip(h,cuts)),idle*T,T*sum(map(len,h)),2*R*len(h)]
def budget(name,rows,pool=False):
    caps=[10800,10800,21600,3900,680] if pool else [10900,10900,21800,3980,695]
    f,g,u,s,w,n,v=map(sum,zip(*rows))
    vals={}
    for key,x,y,cap in zip('LRBSW',[f,g,u,s,w],[n,n,v,n,f+g],caps):
        vals[key]=x/y
        case(name+'/'+key,x*100000<=cap*y,value=x/y,limit=cap/100000)
    families[name]=vals
def grade():
    for name,digest in json.loads(Path('/tests/source.json').read_text()).items():
        path=Path('/workspace')/name
        info=path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size>1048576:raise ValueError(name)
        data=path.read_bytes()
        data.decode()
        if b'\0' in data or fixed(data)!=digest:raise ValueError(name+' fixed bytes')
        for body in re.findall(rb'(?ms)^ *// BEGIN EDIT\n(.*?)^ *// END EDIT$',data):
            code=re.sub(rb'(?s)/\*.*?\*/|//[^\n]*',b'',body)
            if re.search(rb'(?m)^\s*#\s*(?:include|define|undef|line)|\b(?:cudaMemcpy\w*|cudaLaunch\w*|cudaMalloc\w*|system|popen|fopen|ifstream|ofstream|freopen|execve|fork|__global__)\b|<<<',code):
                raise ValueError(name+' forbidden override, extra launch or I/O')
        Path(name).write_bytes(data)
    run('nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda main.cu -o engine'.split(),180)
    run('g++ -I. -O3 -std=c++17 /tests/audit.cpp -o audit'.split(),60)
    panels=[generate(k,j) for k in range(12) for j in range(5)]
    with open('input','w') as out:
        for reads,h in panels:
            print(len(reads),len(h),file=out)
            print(*reads,*h,sep='\n',file=out)
    Path('out').touch(mode=0o600)
    os.chown('out',65534,65534)
    with open('cuda.log','wb') as log:
        run(['./engine','input','out'],120,user=65534,group=65534,extra_groups=[],stderr=log,stdout=subprocess.DEVNULL)
    if not Path('cuda.log').read_bytes()[:256].startswith(b'CUDA device '):raise ValueError('device')
    with open('input') as inp:
        lines=run(['./audit','out'],180,stdin=inp,stdout=subprocess.PIPE).splitlines()
    if len(lines)!=60:raise ValueError('panel count')
    rows=[]
    for i,((reads,h),line) in enumerate(zip(panels,lines)):
        label=names[i//5]
        fields=line.split()
        errors=dict(zip(['left','right','log10p','mean'],map(float,fields[:4])))
        case(label+'/'+str(i%5),max(errors.values())<=1,tolerance_fraction=errors)
        rows.append(metrics(reads,h,list(map(int,fields[4:]))))
        if i%5==4:budget(label,rows[-5:])
    budget('pooled',rows,True)
    mem=Path('/sys/fs/cgroup/memory.peak')
    if mem.exists():families['cgroup_peak_bytes']=int(mem.read_text())
try:grade()
except Exception as exc:case('execution',False,error=str(exc)[:500])
p=sum(c['pass'] for c in cases)
n=len(cases)
result=dict(counts={'total':n,'pass':p,'fail':n-p},families=families,cases=cases)
(logs/'results.json').write_text(json.dumps(result,indent=2))
print(result['counts'],families.get('pooled'),cases[-1])
if p==n==125:(logs/'reward.txt').write_text('1.0\n')
