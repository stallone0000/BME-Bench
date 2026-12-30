import os,signal,subprocess,time
from pathlib import Path
p=subprocess.Popen(['python3','-B','-I','/tests/grade.py'],start_new_session=True)
end=time.monotonic()+565
peak=0
try:
    while p.poll() is None:
        rss=0
        for f in Path('/proc').glob('[0-9]*/statm'):
            try:
                if os.getpgid(int(f.parent.name))==p.pid:
                    rss+=int(f.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError):
                pass
        peak=max(peak,rss)
        if peak>3*1024**3 or time.monotonic()>end:
            raise SystemExit(1)
        time.sleep(.1)
    raise SystemExit(p.returncode)
finally:
    Path('peak').write_text(str(peak))
    try:
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass
