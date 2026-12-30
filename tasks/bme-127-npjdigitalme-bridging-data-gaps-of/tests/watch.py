import os,sys,json,math,shutil,hashlib,subprocess,time,signal
from pathlib import Path
root=Path(sys.argv[1])
rows=root/'rows'
work=root/'work'
peak=0
start=time.monotonic()
def execute():
    global peak
    src=Path('/workspace')
    for line in Path('/tests/locked').read_text().splitlines():
        sha,path=line.split()
        if hashlib.sha256((src/path).read_bytes()).hexdigest()!=sha:
            return 'protected file '+path
    for path in src.rglob('*.py'):
        if path.is_file():
            dest=work/path.relative_to(src)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    with (root/'stdout').open('wb') as out:
        p=subprocess.Popen([sys.executable,'-IB','/tests/audit.py',str(rows)],
            cwd=work,stdout=out,start_new_session=True)
        try:
            while p.poll() is None:
                rss=0
                for path in Path('/proc').glob('[0-9]*/stat'):
                    try:
                        fields=path.read_text().rsplit(')',1)[1].split()
                        if int(fields[2])==p.pid:
                            rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
                    except (OSError,ValueError,IndexError):
                        continue
                peak=max(peak,rss)
                if peak>3*2**30:
                    return 'RSS'
                if time.monotonic()-start>565:
                    return 'timeout'
                time.sleep(.1)
            if p.returncode or out.tell():
                return 'worker exit '+str(p.returncode)+' or stdout'
        finally:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    return ''
error=''
cases=[]
try:
    error=execute()
    if rows.exists():
        for line in rows.read_text().splitlines():
            cases.append(json.loads(line))
except Exception as ex:
    error=str(ex)[:200]
if len(cases)!=12:
    error=error or 'incomplete'
for i in range(len(cases),12):
    cases.append(dict(id=i,family=['shock','hypoxia','renal','fever','drift','gaps'][i//2],error=error))
individual=[.128,.224,.128,.1728]
pool=[.107,.18725,.107,.14445]
families={}
passed=0
for c in cases:
    ok=not error and 'scores' in c and all(x<=l for x,l in zip(c['scores'],individual))
    c['pass']=ok
    passed+=ok
    f=families.setdefault(c['family'],{'total':2,'weight':1/6,'pass':0,'fail':0})
    f['pass' if ok else 'fail']+=1
rms=[]
if all('scores' in c for c in cases):
    rms=[math.sqrt(sum(x*x for x in col)/12) for col in zip(*(c['scores'] for c in cases))]
win=passed==12 and all(x<=l for x,l in zip(rms,pool))
log=Path('/logs/verifier')
(log/'results.json').write_text(json.dumps(dict(counts={'total':12,'pass':passed,'fail':12-passed},
    families=families,cases=cases,pooled=rms,error=error,peak_bytes=peak,
    elapsed=time.monotonic()-start,accepted=win),indent=2))
(log/'reward.txt').write_text('1.0\n' if win else '0.0\n')
