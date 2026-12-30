import json, os, signal, subprocess, sys, time
from pathlib import Path

names = ['shock','hypoxemia','renal','fever','sensor','dropout']
log = Path('/logs/verifier')
out = Path(os.environ['TMPDIR'])/'audit'
start = time.monotonic()
peak = 0
rows = []
def save(reason):
    cases = [dict(family=n, replicate=i, passed=False) for i in range(2) for n in names]
    if not reason:
        cases = rows
    p = sum(c['passed'] for c in cases)
    def counts(k,m):
        return {'total':m,'pass':k,'fail':m-k}
    families = {n:dict(counts(sum(c['passed'] for c in cases if c['family']==n),2),weight=1/6) for n in names}
    data = dict(counts=counts(p,12),families=families,cases=cases,error=reason,
                peak_group_bytes=peak,seconds=time.monotonic()-start)
    if not reason:
        data.update(scores)
    (log/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    (log/'reward.txt').write_text('1.0\n' if p==12 else '0.0\n')

save('incomplete')
def rss(group):
    total = 0
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')',1)[1].split()
            if int(fields[2]) == group:
                total += int(fields[21])
        except (OSError,ValueError,IndexError):
            continue
    return total*os.sysconf('SC_PAGE_SIZE')

try:
    subprocess.run(['sha256sum','-c','--quiet','/tests/locked'], check=True)
    proc = subprocess.Popen([sys.executable,'-B','-s','/tests/audit.py',str(out)],
                            start_new_session=True,stdout=subprocess.PIPE)
    try:
        while proc.poll() is None:
            peak = max(peak,rss(proc.pid))
            if peak > 3*1024**3:
                raise MemoryError('group RSS')
            if time.monotonic()-start > 565:
                raise TimeoutError('suite')
            import select
            if select.select([proc.stdout],[],[],.1)[0] and proc.stdout.read(1):
                raise ValueError('stdout reserved')
        if proc.returncode or proc.stdout.read(1):
            raise RuntimeError('worker exit %s'%proc.returncode)
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    scores = json.loads(out.read_text())
    rows = scores.pop('cases')
    assert len(rows)==12
    save('')
except Exception as e:
    save(repr(e))
