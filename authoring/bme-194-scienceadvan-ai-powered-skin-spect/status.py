import json,re
from pathlib import Path
root=Path(__file__).resolve().parent
seed=json.loads((root/'seed_spec.json').read_text())
report=(root/'A-REPORT.md').read_text()
assert 'OUTSIDE WINDOW' not in report
matches=re.search(r'\| strong_competent_baseline \| 0.0 \| .*? \| (\d+)/12 \|',report)
n=int(matches[1])
assert n>=4
data=dict(status='ready_for_b', task_id=seed['task_id'], subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['push-broom HSI decoding, dark/white and illumination correction','spatially varying chromatic line-spread inversion','skin chromophore and scattering field estimation','masked L1 hyperspectral resampling and frozen image encoder inference'],wrong_controls_failed=4,strong_baseline_failed_regimes=n)
(root/'A-STATUS.json').write_text(json.dumps(data,indent=2)+'\n')
