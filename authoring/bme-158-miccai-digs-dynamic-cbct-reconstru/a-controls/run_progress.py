import json,sys
from pathlib import Path
for run in sys.argv[1:]:
    d=Path(run)
    log=d/'console.log'
    if not log.exists(): continue
    c=[json.loads(l) for l in log.read_text().splitlines() if l.startswith('{"id": "scan_')]
    print(run,len(c), 'scans',sum(x["passed"] for x in c),'passed')
    if not c: continue
    j=d/'logs/verifier/results.json'
    if j.exists(): print('reward',json.loads(j.read_text())['reward'])
    if not run.startswith("oracle"): print([k for k,v in c[-1]['checks'].items() if not v],c[-1].get('error','')[:64])
    if run.startswith('oracle'):
        for k,(a,b) in json.load(open('limits.json')).items():
            vals=[x['metrics'][k] for x in c if k in x['metrics']]
            ratios=[x['metrics'][k]/({'heldout_proj_nrmse_pct':1.42,'tracking_mm':1.48,'jac_det_mae':.029}.get(k,b) if x['metrics'].get('half_fan') else {'tracking_mm':.94,'preview_peak5':.015,'jac_det_mae':.0148}.get(k,b) if x['metrics'].get('short_arc') else b) for x in c if k in x['metrics']]
            if vals:print(f'{k:24s}',*('%6.1f'%v for v in (100*(1-sum(vals)/(len(vals)*a)),100*(1-max(ratios)))))
