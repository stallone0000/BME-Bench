"""Prove the R01 ceiling impossible from an exact prefix, independent of runtime."""
from engine import reconstruct
from synth_endoscope import generate_suite
from run_grader import score_burst, check_physical_invariants, REGIME_LIMITS
import json
suite,_=generate_suite()
name,bursts=suite[0]
scores=[]
for b in bursts[:4]:
    P,Z,C,S=reconstruct(b['depth_obs'],b['rgb_obs'],b['K'],b['prior'])
    assert not check_physical_invariants(P,Z,C,S)
    sc,err=score_burst(P,Z,C,b,S)
    assert not err
    scores.append(sc)
lb={k:sum(v[k] for v in scores)/len(bursts) for k in REGIME_LIMITS}
violations=[k for k in lb if lb[k]>REGIME_LIMITS[k]]
print(json.dumps(dict(regime=name,size=len(bursts),prefix=scores,lower_bounds=lb,limits=REGIME_LIMITS,violations=violations),indent=2))
assert 'position_mm' in violations and 'color' in violations
