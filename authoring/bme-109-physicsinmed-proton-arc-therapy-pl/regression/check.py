import json
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,'/tests')
import fields
import score
import numpy as np

tmp=Path(sys.argv[1])
deadline=time.monotonic()+570
prefix=Path('/tests/motion.py').read_bytes().rstrip(b'\n')
source=Path('/workspace/trajectory.py')
log=Path('/logs/verifier')

def working_set(group):
    rss=0
    for name in Path('/proc').glob('[0-9]*/stat'):
        try:
            parts=name.read_text().rsplit(')',1)[1].split()
            if int(parts[3])==group:
                rss+=int(parts[21])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError,ValueError):
            continue
    return rss

def execute(i,c,row):
    score.require(source.read_bytes().startswith(prefix),'protected library changed')
    inp=tmp/f'{i}.input'
    out=tmp/f'{i}.output'
    inp.write_bytes(pickle.dumps(c,protocol=5))
    out.unlink(missing_ok=True)
    score.require(time.monotonic()<deadline,'total timeout')
    child=subprocess.Popen([sys.executable,'-IB','/tests/invoke.py',inp,out],
        cwd='/workspace',start_new_session=True,stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    peak=0
    try:
        while child.poll() is None:
            peak=max(peak,working_set(child.pid))
            score.require(peak<=3*1024**3,'working memory')
            score.require(time.monotonic()<deadline,'total timeout')
            time.sleep(.04)
    finally:
        try:
            os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        row['peak_bytes']=peak
        inp.unlink()
    score.require(child.returncode==0,'plan process failed or invalid return')
    score.require(out.is_file() and out.stat().st_size<=32768,'missing or oversized output')
    return json.loads(out.read_bytes())

cases=[]
families={}
for i in range(12):
    family=list(fields.REGIMES)[i//2]
    row=dict(id=i,family=family,passed=False)
    start=time.monotonic()
    try:
        c=fields.phantom(i)
        row.update(limits=c['limits'],floor=c['floor'])
        row.update(score.evaluate(c,execute(i,c,row)))
        score.require(row['minimum']>=c['floor'],'coverage floor')
        score.require(max(row['ratios'])<=1,'case ceiling')
        row['passed']=True
    except Exception as exc:
        row['error']=str(exc)[:180]
    row['elapsed']=time.monotonic()-start
    cases.append(row)
    print(json.dumps(row),flush=True)
    f=families.setdefault(family,dict(total=2,weight=1/6,passed=0))
    f['passed']+=int(row['passed'])
means=None
if all('ratios' in r for r in cases):
    means=np.mean([r['ratios'] for r in cases],axis=0).tolist()
passed=sum(r['passed'] for r in cases)
ok=passed==12 and max(means)<=.97
report=dict(counts={'total':12,'pass':passed,'fail':12-passed},families=families,
            cases=cases,mean_ratios=means,aggregate_pass=means is not None and max(means)<=.97)
(log/'results.json').write_text(json.dumps(report,indent=2)+'\n')
(log/'reward.txt').write_text('1.0\n' if ok else '0.0\n')
