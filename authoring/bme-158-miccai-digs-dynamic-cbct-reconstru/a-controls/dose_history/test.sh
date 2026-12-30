#!/bin/bash
set -eu
PYTHONPATH=/tests:/workspace python3 - <<'PY'
from run_verifier import *
from cbct4d.panel import PanelStream
# Compare causal state horizons while keeping the same electronics, geometry and inverse.
results=[]
for spec in get_12_regime_specs():
    item=generate_hidden_case(spec)
    x,gt=item["npz"],item["gt"]
    args=list(zip(*(x[key] for key in ('projections','invalid','gauge','monitor','soft','scatter','retain'))))
    errors={}
    reference=replay_panel_stream(x)
    for steps in [1,2,5,10,None]:
        if steps is None:
            mono,shift=reference
        else:
            estimates=[]
            for k in range(len(args)):
                stream=PanelStream(x["mix"])
                for frame in args[max(0,k-steps+1):k+1]:
                    pred=stream.step(*frame)
                estimates.append(pred)
            mono,shift=map(np.stack,zip(*estimates))
        errors[str(steps or 'all')]=compute_preview_peak5(mono,shift,gt["P_clean_train"],gt["shift_true"],x["dDetector"])
    print(spec.case_id,errors)
    results.append(errors)
summary={k:{'failed':sum(r[k]>LIMITS_SCAN['preview_peak5'] for r in results),
            'mean':sum(r[k] for r in results)/len(results),'max':max(r[k] for r in results)} for k in results[0]}
print(summary)
with open('/logs/ablation.json','w') as f:
    json.dump(dict(windows=results,summary=summary), f, indent=2)
PY
