import json, os, signal, subprocess, sys, time
from pathlib import Path

def memory():
    try:
        fields = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
        return int(fields['anon'])+int(fields['shmem'])
    except (OSError,KeyError):
        total = 0
        for p in Path('/proc').glob('[0-9]*/statm'):
            try:
                total += int(p.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError):
                pass
        return total

start = time.monotonic()
peak = 0
reason = ''
events = Path(sys.argv[1])/'events'
with events.open('w') as log:
    p = subprocess.Popen([sys.executable,'-B',str(Path(__file__).with_name('evaluate.py')),sys.argv[1]],
                         stdout=log,start_new_session=True)
    try:
        while p.poll() is None:
            peak = max(peak,memory())
            if peak>1879048192:
                reason = 'memory'
                break
            if time.monotonic()-start>=570:
                reason = 'timeout'
                break
            time.sleep(.2)
    finally:
        try:
            os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
cases = [json.loads(line) for line in events.read_text().splitlines()]
cases.append(dict(family='Runtime',name=reason or 'completion',passed=p.returncode==0 and not reason and (len(cases)==107 or any(c.get('lower_bound') for c in cases))))
def counts(items):
    n = sum(c['passed'] for c in items)
    return {'total':len(items),'pass':n,'fail':len(items)-n}
result = dict(counts=counts(cases),families={g:counts([c for c in cases if c['family']==g])
              for g in sorted(set(c['family'] for c in cases))},cases=cases,
              peak_bytes=peak,seconds=time.monotonic()-start)
out = Path('/logs/verifier')
(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['counts'],peak,result['seconds'])
if result['counts']['fail']==0:
    (out/'reward.txt').write_text('1.0\n')
