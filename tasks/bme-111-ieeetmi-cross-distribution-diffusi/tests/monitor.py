import json
import os
from pathlib import Path
import subprocess
import sys
import time

start = time.monotonic()
tmp = Path(sys.argv[1])
peak = 0
reason = None
proc = subprocess.Popen([sys.executable,'-IB','/tests/grade.py',str(tmp)])
try:
    while proc.poll() is None:
        total = 0
        for stat in Path('/proc').glob('[0-9]*/statm'):
            try:
                total += int(stat.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError,ValueError):
                continue
        peak = max(peak,total)
        if total>3*1024**3:
            reason = 'memory'
            break
        if time.monotonic()-start>=585:
            reason = 'timeout'
            break
        time.sleep(.1)
finally:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    for status in Path('/proc').glob('[0-9]*/status'):
        try:
            if '\nUid:\t65534\t' in status.read_text():
                os.kill(int(status.parent.name),9)
        except OSError:
            pass
cases = []
if (tmp/'scores').exists():
    cases = json.loads((tmp/'scores').read_text())
cases.append({'name':'resource','family':'execution','pass':reason is None and proc.returncode==0 and len(cases)==18,
              'failure':reason,'peak_bytes':peak,'seconds':time.monotonic()-start})
families = {}
for c in cases:
    key = c['family']
    families[key] = families.get(key,True) and c['pass']
p = sum(c['pass'] for c in cases)
Path('results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':p,'fail':len(cases)-p},
    families=families,cases=cases),indent=2,allow_nan=False))
if p==len(cases):
    Path('reward.txt').write_text('1.0\n')
