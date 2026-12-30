import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from suite import names, panel

logs = Path('/logs/verifier')
cases = []
stats = {}
keys = 'LRBSW'
groups = names+['pooled']


def screen(edit):
    # Ignore comments and literals. Preserve line starts for directive checks.
    edit = re.sub(rb'\\\r?\n', b'', edit)
    tokens = rb"""//[^\n]*|/\*.*?\*/|R"([^\s()\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'"""
    code = re.sub(tokens, b' ', edit, flags=re.S)
    directive = rb'(?m)^\s*#\s*(?:include|include_next|define|undef|line)\b'
    call = (rb'\b(?:system|fopen|freopen|popen|execve|cudaMemcpy|cudaLaunchKernel|'
            rb'cudaMalloc|fork|socket)\s*\(')
    stream = rb'\b(?:std\s*::\s*)?[io]?fstream\b\s*(?:\w+\s*)?[({]'
    if (re.search(directive,code) or re.search(call,code) or
            re.search(stream,code) or b'<<<' in code):
        raise ValueError('forbidden override, I/O or extra launch')


def stage():
    for name,digest in json.loads((root/'fixed.json').read_text()).items():
        p = Path('/workspace')/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>1048576:
            raise ValueError(name)
        raw = p.read_bytes()
        if b'\0' in raw:
            raise ValueError(name)
        fixed = re.sub(rb'(?ms)^([ ]*// BEGIN EDIT\n).*?(?=^[ ]*// END EDIT$)',rb'\1',raw)
        if hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError('fixed source '+name)
        for edit in re.findall(rb'(?ms)^[ ]*// BEGIN EDIT\n(.*?)(?=^[ ]*// END EDIT$)',raw):
            screen(edit)
        Path(name).write_bytes(raw)


def run(args,limit,monitor=False):
    start=time.monotonic()
    sample=start
    with open('process.log','wb') as out:
        proc=sp.Popen(args,start_new_session=True,stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>limit:
                    raise TimeoutError(args[0])
                if monitor:
                    try:
                        status=Path(f'/proc/{proc.pid}/status').read_text()
                    except (FileNotFoundError,ProcessLookupError):
                        continue
                    rss=re.search(r'VmHWM:\s+(\d+)',status)
                    if rss:
                        stats['peak_kib']=max(stats.get('peak_kib',0),int(rss[1]))
                    if Path('out').exists() and Path('out').stat().st_size>1024**3:
                        raise ValueError('excess output')
                    if time.monotonic()>=sample:
                        sample=time.monotonic()+.4
                        try:
                            rows=sp.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],timeout=2,stderr=sp.DEVNULL,text=True)
                            for row in rows.splitlines():
                                pid,mem=row.split(', ')
                                if pid==str(proc.pid) and mem.isdigit():
                                    stats['gpu_mib']=max(stats.get('gpu_mib',0),int(mem))
                        except (OSError,ValueError,sp.SubprocessError):
                            pass
                    if stats.get('peak_kib',0)+1024*stats.get('gpu_mib',0)>3*1024**2:
                        raise ValueError('memory')
                time.sleep(.04)
            if proc.returncode:
                raise RuntimeError(args[0]+' exit '+str(proc.returncode))
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    if monitor:
        stats['engine_sec']=time.monotonic()-start
        if b'CUDA device ' not in Path('process.log').read_bytes()[:4096]:
            raise ValueError('missing device')


def costs(reads,h,cuts):
    t=sum(len(x[0]) for x in reads)
    a={s[:c] for s,c in zip(h,cuts)}
    b={s[c:] for s,c in zip(h,cuts)}
    def idle(side):
        l=sorted(map(len,side),reverse=True)
        return sum(l[i-i%4]-v for i,v in enumerate(l))
    return [t*sum(map(len,h)),t*sum(map(len,a)),t*sum(map(len,b)),
            len(reads)*(len(a)+len(b)),2*len(reads)*len(h),
            t*sum(abs(2*c-len(s)) for s,c in zip(h,cuts)),t*(idle(a)+idle(b))]


def grade():
    stage()
    build_start=time.monotonic()
    run(['nvcc','-std=c++17','-O3','-arch=sm_121','--extended-lambda','main.cu','-o','engine'],240)
    stats["build_sec"]=time.monotonic()-build_start
    panels=[panel(k,p) for k in range(12) for p in range(5)]
    with open('in','w') as f:
        for reads,h in panels:
            print(len(reads),len(h),file=f)
            for read in reads:
                print(*read,file=f)
            print(*h,sep='\n',file=f)
    run(['./engine','in','out'],120,True)
    run(['g++','-O3','-std=c++17',str(root/'reference.cpp'),'-o','ref'],40)
    run(['./ref'],150)
    lines=Path('process.log').read_text().splitlines()
    if len(lines)!=60:
        raise ValueError('panel count')
    values=[]
    for j,((reads,h),line) in enumerate(zip(panels,lines)):
        row=list(map(int,line.split()))
        values.append(costs(reads,h,row[:-3]))
        for label,errors in zip(['left','right','answer'],row[-3:]):
            cases.append(dict(family=names[j//5],name=f'{label}-{j%5}',errors=errors,passed=errors==0))
    for k,g in enumerate(groups):
        pooled=g=='pooled'
        n,f,b,u,v,s,w=map(sum,zip(*(values if pooled else values[5*k:5*k+5])))
        limits=[10800,10800,21600,3900,680] if pooled else [10900,10900,21800,3980,695]
        for key,x,y,l in zip(keys,[f,b,u,s,w],[n,n,v,n,f+b],limits):
            cases.append(dict(family=g,name=key,value=x/y,limit=l/100000,passed=x*100000<=l*y))


try:
    grade()
except Exception as exc:
    stats['failure']=str(exc)[:300]
    cases.clear()
    for g in groups:
        for name in ([] if g=='pooled' else [f'{s}-{i}' for i in range(5) for s in ['left','right','answer']])+list(keys):
            cases.append(dict(family=g,name=name,passed=False))


def counts(rows):
    n=len(rows)
    p=sum(c['passed'] for c in rows)
    return {'total':n,'pass':p,'fail':n-p}


result=dict(counts=counts(cases),families={g:counts([c for c in cases if c['family']==g]) for g in groups},cases=cases,stats=stats)
(logs/'results.json').write_text(json.dumps(result,indent=2)+'\n')
(logs/'reward.txt').write_text('1.0\n' if len(cases)==245 and not result['counts']['fail'] else '0.0\n')
print(result['counts'],stats)
