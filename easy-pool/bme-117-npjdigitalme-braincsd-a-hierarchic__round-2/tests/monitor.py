import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def memory():
    try:
        stats = dict(x.split() for x in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
        return int(stats['anon'])+int(stats['shmem'])
    except (OSError,KeyError):
        total = 0
        for path in Path('/proc').glob('[0-9]*/statm'):
            try:
                total += int(path.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError):
                pass
        return total


start = time.monotonic()
peak = 0
cases = []
try:
    proc = subprocess.Popen([sys.executable,'-IB','-X','pycache_prefix='+sys.argv[1]+'.cache',Path(__file__).with_name('score.py'),sys.argv[1]],
                            start_new_session=True)
    try:
        while proc.poll() is None:
            peak = max(peak,memory())
            if peak > 1879048192:
                raise MemoryError('memory limit')
            if time.monotonic()-start > 570:
                raise TimeoutError('evaluation timeout')
            try:
                proc.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError('evaluation exited %s'%proc.returncode)
        cases = json.loads(Path(sys.argv[1]).read_text())
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
except Exception as exc:
    cases = [dict(family='Runtime',passed=False,error=str(exc))]


def counts(rows):
    p = sum(c['passed'] for c in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}

families = {k:counts([c for c in cases if c['family']==k]) for k in sorted({c['family'] for c in cases})}
result = dict(counts=counts(cases),families=families,cases=cases,peak_bytes=peak,seconds=time.monotonic()-start)
logs = Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(result,indent=2))
(logs/'reward.txt').write_text('1.0\n' if len(cases)==97 and all(c['passed'] for c in cases) else '0.0\n')
