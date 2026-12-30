import os,sys,signal,subprocess,time,json
from pathlib import Path
logs=Path('/logs/verifier')
start=time.monotonic()
p=subprocess.Popen([sys.executable,'-IB','/tests/verify.py',sys.argv[1]],start_new_session=True)
peak=0
reason=''
while p.poll() is None:
    rss=0
    for f in Path('/proc').glob('[0-9]*/statm'):
        try:rss+=int(f.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError):pass
    peak=max(peak,rss)
    if peak>3*1024**3:reason='memory'
    if time.monotonic()-start>=548:reason='timeout'
    if reason:
        os.killpg(p.pid,signal.SIGTERM)
        time.sleep(2)
        break
    time.sleep(.1)
try:os.killpg(p.pid,signal.SIGKILL)
except ProcessLookupError:pass
if p.wait() or reason:(logs/'reward.txt').write_text('0.0\n')
f=logs/'results.json'
data=json.loads(f.read_text())
data.update(peak_bytes=peak,elapsed=time.monotonic()-start,termination=reason)
f.write_text(json.dumps(data,indent=2))
