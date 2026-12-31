from metrics import root,read,limits,margins
import json
seed=json.loads((root/'seed_spec.json').read_text())
r=read('strong_competent_baseline')
counts=[sum(a>b for a,b in zip(r[str(i)],limits[1])) for i in range(12)]
for name in ('dev1','dev2','fresh1','fresh2','blind1','blind2'):
    out=read(name)
    assert out['reward']==[1.]
    assert all(15<=x<=24 for key in ['mean','max'] for x in margins(out,key))
assert sum(v>=2 for v in counts)>=4
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
    '12-lead beat morphology and rate-dependent repolarization timing',
    'masked attention over multiview ventricular section measurements',
    'paired electrical and mechanical calibration',
    'bidirectional contrastive alignment and phenotype-aware retrieval'
],wrong_controls_failed=4,strong_baseline_failed_regimes=sum(v>=2 for v in counts))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
