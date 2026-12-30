import json,os,signal,subprocess,sys,time
from pathlib import Path
logs=Path('/logs/verifier')
(logs/'reward.txt').write_text('0.0\n')
start=time.monotonic()
peak=0
def sample():
    tree={}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=path.read_text().rsplit(')',1)[1].split()
            tree[int(path.parent.name)]=(int(fields[1]),int(fields[21]))
        except (OSError,ValueError,IndexError): pass
    ids={int(sys.argv[2])}
    while True:
        more={pid for pid,(pp,_) in tree.items() if pp in ids}-ids
        if not more: break
        ids.update(more)
    return ids,sum(tree.get(pid,(0,0))[1] for pid in ids)*os.sysconf('SC_PAGE_SIZE')
result=dict(cases=[],families={})
p=None
failure=None
try:
    p=subprocess.Popen([sys.executable,'-E','-B','/tests/judge.py',sys.argv[1]])
    while p.poll() is None:
        tick=time.monotonic()
        ids,rss=sample()
        peak=max(peak,rss)
        if peak>3*2**30 or tick-start>540: raise RuntimeError('memory or timeout')
        time.sleep(max(0,.05-time.monotonic()+tick))
    if p.returncode: raise RuntimeError('grader exit '+str(p.returncode))
    result=json.loads(Path(sys.argv[1]).read_text())
except Exception as exc:
    failure=str(exc)
    for pid in sample()[0]-{int(sys.argv[2]),os.getpid()}:
        try: os.kill(pid,signal.SIGKILL)
        except ProcessLookupError: pass
    if p: p.wait()
cases=result['cases']
cases.append({'family':'resources','check':'rss/time','pass':failure is None,'error':failure})
result['families']['resources']=dict(peak_bytes=peak,seconds=time.monotonic()-start,passed=failure is None)
n=len(cases)
k=sum(c['pass'] for c in cases)
result['counts']={'total':n,'pass':k,'fail':n-k}
(logs/'results.json').write_text(json.dumps(result,indent=2))
if k==n: (logs/'reward.txt').write_text('1.0\n')
print(result['counts'],result['families']['resources'])
