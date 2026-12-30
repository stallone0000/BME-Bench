import glob,json,os,signal,subprocess,sys,time
start=time.monotonic()
p=subprocess.Popen([sys.executable,'-IB','/tests/grade.py',sys.argv[1]],start_new_session=True)
peak=0
error=None
while True:
    rss=0
    for path in glob.glob('/proc/[0-9]*/statm'):
        try:
            with open(path) as f:
                rss+=int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError,ValueError):
            continue
    peak=max(peak,rss)
    if peak>3*2**30:
        error='memory'
    elif time.monotonic()-start>=585:
        error='timeout'
    if error or p.poll() is not None:
        break
    time.sleep(.099)
try:
    os.killpg(p.pid,signal.SIGKILL)
except ProcessLookupError:
    pass
p.wait()
with open('results.json') as f:
    report=json.load(f)
if error or p.returncode:
    report.update(counts=dict(total=1,**{'pass':0,'fail':1}),families={'runtime':False},
                  cases=[{'name':error or 'controller failure','pass':False}])
report.update(peak_bytes=peak,seconds=time.monotonic()-start)
with open('results.json','w') as f:
    json.dump(report,f,indent=2)
sys.exit(int(report['counts']['fail']!=0))
