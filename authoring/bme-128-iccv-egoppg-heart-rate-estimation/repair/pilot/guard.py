import json,os,signal,subprocess,sys,time
from pathlib import Path

stat = Path('/sys/fs/cgroup/memory.stat')
def usage():
    values = dict(line.split() for line in stat.read_text().splitlines())
    return int(values['anon'])+int(values['shmem'])

start = time.monotonic()
p = subprocess.Popen([sys.executable,'-IB','/tests/grade.py',sys.argv[1]])
peak = 0
while p.poll() is None:
    peak = max(peak,usage())
    if peak > 3*1024**3:
        p.kill()
        p.wait()
        Path('reward.txt').write_text('0.0\n')
        Path('results.json').write_text(json.dumps(dict(counts={'total':1,'pass':0,'fail':1},
            families={},cases=[dict(name='memory',passed=False)])))
        break
    time.sleep(.02)
else:
    if p.returncode:
        sys.exit(1)
path = Path('results.json')
result = json.loads(path.read_text())
result.update(peak_bytes=peak,seconds=time.monotonic()-start)
path.write_text(json.dumps(result,indent=2))
