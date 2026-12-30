import json,os,subprocess,sys,time
from pathlib import Path

logs = Path('/logs/verifier')
proc = subprocess.Popen([sys.executable,'-IB','/tests/grade.py'])
peak = 0
start = time.monotonic()
reason = None
while proc.poll() is None:
    rss = 0
    for p in Path('/proc').glob('[0-9]*/statm'):
        try:
            rss += int(p.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError):
            continue
    peak = max(peak,rss)
    if peak>3*2**30:
        reason = 'memory'
        proc.kill()
        break
    time.sleep(.1)
if proc.wait():
    reason = reason or 'controller'
cases = json.loads(Path('cases').read_text()) if Path('cases').exists() else []
cases.append(dict(name='resources',family='resources',peak_bytes=peak,seconds=time.monotonic()-start,
                  error=reason,**{'pass':reason is None and bool(cases) and cases[-1]['name']=='complete'}))
families = {}
for case in cases:
    for counts in (families.setdefault(case['family'],dict(total=0,**{'pass':0,'fail':0})),):
        counts['total']+=1
        counts['pass' if case['pass'] else 'fail']+=1
passed = sum(c['pass'] for c in cases)
(logs/'results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
                                             families=families,cases=cases),indent=2,allow_nan=False))
if passed==len(cases):
    (logs/'reward.txt').write_text('1.0\n')
