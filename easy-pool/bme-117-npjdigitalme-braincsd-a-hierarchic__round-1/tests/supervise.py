import json, os, signal, subprocess, sys, time
from pathlib import Path

def usage():
    try:
        stats = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
        return int(stats['anon'])+int(stats['shmem'])
    except (KeyError,OSError):
        total = 0
        for p in Path('/proc').glob('[0-9]*/statm'):
            try:
                total += int(p.read_text().split()[1])
            except (OSError,IndexError):
                pass
        return total*os.sysconf('SC_PAGE_SIZE')

start = time.monotonic()
temp = Path(sys.argv[1])/'checks'
p = subprocess.Popen([sys.executable,'-B','/tests/evaluate.py',str(temp)],start_new_session=True)
peak = 0
cases = []
try:
    while True:
        peak = max(peak,usage())
        if peak>3221225472:
            raise MemoryError('memory limit')
        if time.monotonic()-start>570:
            raise TimeoutError('evaluation timeout')
        if p.poll() is not None:
            break
        time.sleep(.2)
    if p.returncode:
        raise RuntimeError(f'worker exit {p.returncode}')
    cases = json.loads(temp.read_text())
except Exception as exc:
    if temp.exists():
        try:
            cases = json.loads(temp.read_text())
        except ValueError:
            pass
    cases.append(dict(family='Evaluation',name=str(exc),passed=False))
finally:
    try:
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
cases.append(dict(family='Resources',name='memory and time',peak_bytes=peak,
                  seconds=time.monotonic()-start,passed=peak<=3221225472 and time.monotonic()-start<=570))
def counts(items):
    passed = sum(x['passed'] for x in items)
    return {'total':len(items),'pass':passed,'fail':len(items)-passed}
families = {k:counts([x for x in cases if x['family']==k]) for k in sorted({x['family'] for x in cases})}
summary = counts(cases)
logs = Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(dict(counts=summary,families=families,cases=cases),indent=2))
print(summary, cases[-1])
if summary['total']==106 and not summary['fail']:
    (logs/'reward.txt').write_text('1.0\n')
