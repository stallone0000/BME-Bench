"""Run a sequence of isolated checks, recording all measurements."""
import json,subprocess,runpy,sys
from pathlib import Path
seeds=json.loads(Path('logs-r2/seeds.json').read_text())
read=runpy.run_path('read-results.py')['read']
for name in sys.argv[1:]:
    print('Start',name,flush=True)
    subprocess.run(['bash','check.sh',name,str(seeds.get(name,seeds['dev1']))],check=True,stdout=subprocess.DEVNULL)
    if name=='smoke':continue
    d=read(name)
    print(name,d['reward'],d['counts'],d['runtime'],flush=True)
    assert d['counts']['total']==41 and len(d['summary_metrics'])==5
    assert d['reward']==float(name in seeds)
