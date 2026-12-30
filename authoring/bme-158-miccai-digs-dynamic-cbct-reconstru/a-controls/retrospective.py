"""Sensitivity analysis only. Never replaces a Docker verdict."""
from pathlib import Path
import hashlib,json
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
limits=json.loads((w/'limits.json').read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def raw(run):
    folder=w/'oracle'/run
    manifest=[l.split('  ',1)[0] for l in (folder/'inputs.sha256').read_text().splitlines()]
    for p in (task/'solution/solve.sh',task/'tests/worker_runner.py'):
        assert digest(p) in manifest,(run,str(p))
    if run in ['dev','pre_release','prior','final','release','scored-r2','repeat-dev']:
        assert digest(task/'tests/phantom_sim.py') in manifest
    r=json.loads((folder/'logs/verifier/results.json').read_text())
    assert r['counts']['pass']==19
    scans=[c['metrics'] for c in r['cases'][4:16]]
    def limit(key,i):
        if i in (5,6): return {'tracking_mm':1.48,'jac_det_mae':.029,'heldout_proj_nrmse_pct':1.42}.get(key,limits[key][1])
        if i in (7,8,12):
            if key=='tracking_mm': return .94
            if key=='jac_det_mae': return .0148
            if key=='preview_peak5': return .015
        return limits[key][1]
    def margins(k):
        vals=[s[k] for s in scans]
        return [100*(1-sum(vals)/(12*limits[k][0])),100*(1-max(v/limit(k,i) for i,v in enumerate(vals,1)))]
    return dict(original_reward=r['reward'],original_seconds=r['elapsed_sec'],retrospective_only={k:margins(k) for k in limits})
data={}
for run in ['dev','validation','paired','pre_release','first_subjects','replication','prior','second_subjects','confirmation','final','heldout','release','unseen','scored-r2','blind-r2','repeat-dev','repeat-blind']:
    item=raw(run)
    data[run]=item
    vals=list(item['retrospective_only'].values())
    print(run,'binding bounds / biggest secondary margin',*(round(k,2) for k in [min(map(min,vals)),max(map(min,vals)),max(map(max,vals))]))
(w/'retrospective.json').write_text(json.dumps(data,indent=2)+'\n')
