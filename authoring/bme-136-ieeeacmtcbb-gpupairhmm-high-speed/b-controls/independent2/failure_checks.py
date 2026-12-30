"""Exercise the frozen runner and result writer with controlled process failures."""
from pathlib import Path
import json
import tempfile
import os
import sys
import resource

src=Path('tasks')/Path(__file__).resolve().parents[2].name/'tests/verify.py'
src=src.resolve()
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
for name,args,limit,reason in [
    ('crash',[sys.executable,'-c','import os; os.abort()'],2,'exit -6'),
    ('timeout',['sleep','30'],0.1,'sleep'),
    ('memory',['sleep','30'],2,'memory')]:
    with tempfile.TemporaryDirectory() as tmp:
        original=Path.cwd()
        os.chdir(tmp)
        try:
            ns={'__file__':str(src)}
            prefix,suffix=src.read_text().split('try:\n    grade()')
            exec(prefix,ns)
            ns['logs']=Path(tmp)
            if name=='memory':
                ns['stats']['peak_kib']=3145729
            exec(f'try:\n    run({args!r},{limit},True)'+suffix,ns)
            r=json.loads(Path('results.json').read_text())
            assert reason in r['stats']['failure']
            assert r['counts']=={'total':245,'pass':0,'fail':245}
            assert Path('reward.txt').read_text().strip()=='0.0'
            print(name,'passed')
        finally:
            os.chdir(original)
