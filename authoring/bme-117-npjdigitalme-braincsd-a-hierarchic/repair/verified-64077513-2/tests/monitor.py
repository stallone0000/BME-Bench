import os,sys,time,json,signal,subprocess
from pathlib import Path
folder=Path(sys.argv[1])
logs=Path('/logs/verifier')
def memory():
    try:
        values=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
        return int(values['anon'])+int(values['shmem'])
    except (OSError,KeyError):
        total=0
        for f in Path('/proc').glob('[0-9]*/statm'):
            try: total+=int(f.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError): pass
        return total
start=time.monotonic()
peak=0
reason=''
p=subprocess.Popen([sys.executable,'-IB','/tests/judge.py',str(folder)],start_new_session=True)
try:
    while True:
        peak=max(peak,memory())
        if peak>3221225472: reason='memory'
        elif time.monotonic()-start>=570: reason='timeout'
        elif p.poll() is not None:
            if p.returncode: reason='exit %d'%p.returncode
            break
        if reason: break
        time.sleep(.2)
finally:
    try: os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError: pass
    p.wait()
cases=json.loads((folder/'state').read_text()) if (folder/'state').exists() else []
cases.append(dict(family='Execution',name='completion and resources',passed=not reason and len(cases)==103,
                  reason=reason,peak_bytes=peak,seconds=time.monotonic()-start))
def counts(rows):
    n=sum(r['passed'] for r in rows)
    return {'total':len(rows),'pass':n,'fail':len(rows)-n}
families={k:counts([r for r in cases if r['family']==k]) for k in sorted(set(r['family'] for r in cases))}
result=dict(counts=counts(cases),families=families,cases=cases)
(logs/'results.json').write_text(json.dumps(result,indent=2))
if not result['counts']['fail']: (logs/'reward.txt').write_text('1.0\n')
