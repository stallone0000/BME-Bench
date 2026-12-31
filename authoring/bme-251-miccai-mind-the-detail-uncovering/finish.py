from report import *
seed=json.loads((a/'seed_spec.json').read_text())
for d in oracle:
    for k,lim in [('mean',pool),('worst',[1]*5),('peak',hard)]:
        assert all(.76<=x/y<=.85 for x,y in zip(d[k],lim))
assert end['elapsed']<=120 and end['memory']<=3
assert len((a/'regrade.txt').read_text().splitlines())==9
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['multicoil complex Cartesian MRI with coil combination','box-feature gradient search for bounded alternative reconstructions','joint inference of drift and focal tissue change','independent forward residual and regional contrast coverage'],wrong_controls_failed=len(negative),strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
