import json,os,signal,sys,subprocess,time
from pathlib import Path

start = time.monotonic()
p = subprocess.Popen([sys.executable,'-IB','/tests/grade.py',sys.argv[1]],start_new_session=True)
peak = 0
error = None
try:
    while True:
        rss = 0
        for f in Path('/proc').glob('[0-9]*/statm'):
            try:
                rss += int(f.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError):
                pass
        peak = max(peak,rss)
        if peak > 3*1024**3:
            raise ValueError('RSS')
        if time.monotonic()-start >= 585:
            raise ValueError('timeout')
        if p.poll() is not None:
            if p.returncode:
                raise ValueError('controller exit')
            break
        time.sleep(.1)
except Exception as exc:
    error = str(exc)
finally:
    try:
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
cases = []
path = Path(sys.argv[1],'progress')
if path.exists():
    for line in path.read_text().splitlines():
        try:
            cases.append(json.loads(line))
        except ValueError:
            error = 'interrupted'
cases.append(dict(name='execution',**{'pass':error is None and len(cases)==17},
                  peak_bytes=peak,seconds=time.monotonic()-start,error=error))
passed = sum(c['pass'] for c in cases)
result = dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              families={c['name']:c['pass'] for c in cases},cases=cases)
Path('results.json').write_text(json.dumps(result,indent=2))
if passed==len(cases):
    Path('reward.txt').write_text('1.0\n')
