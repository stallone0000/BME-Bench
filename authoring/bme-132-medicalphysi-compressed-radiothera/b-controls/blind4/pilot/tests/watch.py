import os, signal, subprocess, sys, time
from pathlib import Path

work = Path(sys.argv[1])
start = time.monotonic()
p = subprocess.Popen([sys.executable,'-IB','/tests/grade.py',str(work)])
peak = 0
failure = ''
while p.poll() is None:
    rss = 0
    for path in Path('/proc').glob('[0-9]*/statm'):
        try:
            rss += int(path.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError):
            pass
    peak = max(peak,rss)
    if rss>3*1024**3 or time.monotonic()-start>=548:
        failure = 'memory' if rss>3*1024**3 else 'deadline'
        p.terminate()
        break
    time.sleep(.1)
for sig in [signal.SIGTERM,signal.SIGKILL]:
    for path in work.glob('*.pid'):
        try:
            os.killpg(int(path.read_text()),sig)
        except (OSError,ValueError):
            pass
    if failure and sig==signal.SIGTERM:
        time.sleep(2)
if p.poll() is None:
    p.kill()
print('peak RSS',peak,'bytes',failure,flush=True)
if not p.wait() and not failure and (work/'success').exists():
    Path('/logs/verifier/reward.txt').write_text('1.0\n')
