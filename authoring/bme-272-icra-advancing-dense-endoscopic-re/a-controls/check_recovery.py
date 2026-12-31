"""Cross-check against the archived trial's unrounded regime scores."""
import json
import numpy as np
from engine import reconstruct
from synth_endoscope import generate_burst, REGIMES
from run_grader import score_burst
expected=json.load(open('/recorded.json'))['regime_metrics'][REGIMES[0]['name']]
scores=[]
for child in np.random.SeedSequence(2026123107).spawn(13)[0].spawn(7):
    b=generate_burst(REGIMES[0],int(child.generate_state(1)[0]))
    out=reconstruct(b['depth_obs'],b['rgb_obs'],b['K'],b['prior'])
    sc,err=score_burst(*out,b)
    assert not err
    scores.append(sc)
for k,ref in expected.items():
    val=float((min if k=='min_mass' else np.mean)([s[k] for s in scores]))
    print(k,ref,val,abs(ref-val))
    assert abs(val-ref)<1e-10
