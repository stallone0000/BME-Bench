"""Grade control measurements using the installed verifier's limits. No rewriting of receipts."""
from pathlib import Path
import math, json
from run_verifier import LIMITS_MEAN, scan_limit

def evaluate(records):
    assert len(records)==12 and len({c['family'] for c in records})==6
    assert len({c['id'] for c in records})==12
    cases=[]
    from phantom_sim import get_12_regime_specs
    for c,spec in zip(records,get_12_regime_specs()):
        assert c['id']==spec.case_id
        m=c['metrics']
        assert all(v for k,v in c['checks'].items() if not k.startswith('sla_'))
        assert c['checks']['dynamic_backward']
        limits={k:scan_limit(k,m['half_fan'],m['short_arc'],m['high_lag'],spec.nt) for k in LIMITS_MEAN}
        assert m['preview_peak5']<=limits['preview_peak5']
        errors={k:m[k] for k in limits}
        assert all(math.isfinite(v) for v in errors.values())
        cases.append(dict(id=c['id'],family=c['family'],errors=errors,limits=limits,
                          misses=[k for k in errors if errors[k]>limits[k]]))
    means={k:sum(c['errors'][k] for c in cases)/12 for k in LIMITS_MEAN}
    misses=[k for k in means if means[k]>LIMITS_MEAN[k]]
    fails=[c for c in cases if len(c['misses'])>=2]
    assert len(fails)>=4 and len({c['family'] for c in fails})>=2 and len(misses)>=2
    return dict(scans=cases,pooled=means,failed_axes=misses,failed_regimes=len(fails),reward=0.0)

original=json.loads(Path('/original.json').read_text())
assert original['counts']['pass']==19
runs={'role_b':evaluate(original['cases'][4:16])}
raw=[json.loads(line) for line in Path('/fresh.log').read_text().splitlines() if line.startswith('{"id":')]
runs['fresh_docker']=evaluate(raw)
print(json.dumps(runs,indent=2))
