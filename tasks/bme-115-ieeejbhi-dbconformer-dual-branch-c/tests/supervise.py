import os,sys,time,signal,json,subprocess
from pathlib import Path
start = time.monotonic()
logs = Path('/logs/verifier')
peak = 0
cases = []
try:
    p = subprocess.Popen([sys.executable,'-B','judge.py',sys.argv[1]],start_new_session=True)
    while p.poll() is None:
        tick = time.monotonic()
        rss = 0
        for f in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields = f.read_text().rsplit(')',1)[1].split()
                if int(fields[2])==p.pid or int(f.parent.name) in (os.getpid(),os.getppid()):
                    rss += int(fields[21])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,ValueError,IndexError):
                pass
        peak = max(peak,rss)
        if peak>3*1024**3 or tick-start>=540:
            raise RuntimeError('memory' if peak>3*1024**3 else 'timeout')
        time.sleep(max(0,.05+tick-time.monotonic()))
    if p.returncode:
        raise RuntimeError('judge exit '+str(p.returncode))
    cases = json.loads(Path(sys.argv[1]).read_text())
    cases.append(dict(family='resources',passed=True))
except Exception as e:
    cases = [dict(family='execution',passed=False,error=str(e))]
finally:
    if 'p' in globals():
        try:
            os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
def counts(rows):
    passed = sum(c['passed'] for c in rows)
    return {'total':len(rows),'pass':passed,'fail':len(rows)-passed}
families = {k:counts([c for c in cases if c['family']==k]) for k in sorted(set(c['family'] for c in cases))}
result = dict(counts=counts(cases),families=families,cases=cases,peak_bytes=peak,seconds=time.monotonic()-start)
(logs/'results.json').write_text(json.dumps(result,indent=2))
(logs/'reward.txt').write_text('0.0\n' if result['counts']['fail'] else '1.0\n')
