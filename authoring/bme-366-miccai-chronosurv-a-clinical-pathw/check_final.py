import json
from pathlib import Path
import report
s=report.seed
strong_failed=sum(map(bool,report.strong['failed']))
assert report.multi >= 4 and strong_failed >= report.multi
assert report.read('../pilot/dev.1')['rows']==report.runs['dev'][0]['rows']
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,
    repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=[
    'Multistream feature harmonization under coupled latent acquisition versions',
    'Patient-specific masked patch attention, directed clinical-step propagation and master aggregation',
    'Right-censored time-varying logistic hazard calibration and cumulative survival'],
    wrong_controls_failed=len(report.ctrl),strong_baseline_failed_regimes=strong_failed,
    strong_baseline_multi_axis_failed_regimes=report.multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
