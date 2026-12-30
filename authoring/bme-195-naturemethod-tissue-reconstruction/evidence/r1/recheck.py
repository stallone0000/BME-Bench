"""Independent score aggregation checks from the retained verifier JSON lines."""
import json
from pathlib import Path
from statistics import mean
e=Path(__file__).resolve().parent
for path in sorted(e.glob('*.log')):
    lines=path.read_text().splitlines()
    if not any(s.startswith('{') for s in lines):
        continue
    result=json.loads(next(s for s in lines if s.startswith('{')))
    assert len(result['cases'])==46
    assert all(abs(a-mean(v))<1e-15 for a,v in zip(result['regimes']['pooled'],zip(*(v for k,v in result['regimes'].items() if k!='pooled'))))
    assert result['reward']==float(all(c['pass'] for c in result['cases']))
    for c in result['cases']:
        if 'ceiling' in c['details']:
            assert c['pass']==(c['details']['value']<=c['details']['ceiling'])
    print(path.stem,result['seed'],result['reward'],result['elapsed'],sum(c['pass'] for c in result['cases']))
