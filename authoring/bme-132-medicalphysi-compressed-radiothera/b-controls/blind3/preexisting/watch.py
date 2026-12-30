from pathlib import Path
import os
import time
import signal
import subprocess
import sys
import json

sys.path.insert(0,'/tests')
from courses import names

log = Path('/logs/verifier')
peak = 0


def fail(reason):
    (log/'reward.txt').write_text('0.0\n')
    (log/'results.json').write_text(json.dumps(dict(
        counts={'total':12,'pass':0,'fail':12},
        families={name:dict(total=2,passed=0,weight=1/6) for name in names},
        cases=[dict(id=i,family=names[i//2],errors=[reason]) for i in range(12)],
        peak_bytes=peak)))


fail('incomplete verification')
start = time.monotonic()
p = subprocess.Popen([sys.executable,'-IB','/tests/run.py',sys.argv[1]],start_new_session=True)
page = os.sysconf('SC_PAGE_SIZE')
while True:
    rss = 0
    for f in Path('/proc').glob('[0-9]*/statm'):
        try:
            rss += int(f.read_text().split()[1])*page
        except (OSError,IndexError):
            continue
    peak = max(peak,rss)
    if peak>3*1024**3 or time.monotonic()-start>=548:
        reason = 'memory' if peak>3*1024**3 else 'timeout'
        for sig in (signal.SIGTERM,signal.SIGKILL):
            try:
                os.killpg(p.pid,sig)
            except ProcessLookupError:
                break
            if sig==signal.SIGTERM:
                time.sleep(2)
        fail(reason)
        break
    if p.poll() is not None:
        if p.returncode:
            fail('verifier exit')
        else:
            result = json.loads((log/'results.json').read_text())
            result.update(peak_bytes=peak,elapsed=time.monotonic()-start)
            (log/'results.json').write_text(json.dumps(result,indent=2))
        break
    time.sleep(.1)
