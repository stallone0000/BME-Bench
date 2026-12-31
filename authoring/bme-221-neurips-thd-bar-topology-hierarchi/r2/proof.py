from pathlib import Path
import sys,hashlib
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
old=t.parents[1]/'easy-pool'/(t.name+'__round-1')
q=Path('environment/model/norm_ms_quantizer.py')
prefix=(t/q).read_bytes().split(b'    def forward(self, frame):')[0]
assert len(prefix)==4768
digest=lambda b:hashlib.sha256(b).hexdigest()
for f in ['environment/model/standard_1020_chorder.py',q,'environment/model/__init__.py','environment/smoke.py']:
    assert (t/f).read_bytes()==(old/f).read_bytes()
w=a/'a-controls/r1_winner'
assert (w/q.name).read_bytes().startswith(prefix)
for n in sys.argv[1:]:
    log=(a/'r2'/n/'run.log').read_text()
    for f in [t/'environment/CONTRACT.md',*list((t/'tests').glob('*.py'))]:
        b=f.read_bytes()
        seed=n.split('-')[-1]
        if seed!='dev' and f.name=='run_verifier.py':
            b=b.replace(b'SCORED_SEED_BASE = 33481701',b'SCORED_SEED_BASE = '+seed.encode())
        assert digest(b) in log,(n,f)
    label=n.split('-')[0]
    if label=='r1_winner':
        for f in w.glob('*.py'):assert digest(f.read_bytes()) in log
    elif label=='nop':assert digest((t/q).read_bytes()) in log
    else:
        inc=(t/'solution' if label.startswith('oracle') else a/'a-controls'/label)/'encoder.inc'
        assert digest(prefix+inc.read_bytes()) in log
    print(n,'verified')
