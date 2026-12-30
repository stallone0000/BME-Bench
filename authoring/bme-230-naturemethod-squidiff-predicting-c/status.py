from report import *
# Check both required suites on all axes, including the maximum per regime.
for run in ['dev1','dev2','stress1','stress2']:
    for key,ceilings in zip(['means','maxima'],limits):
        assert all(.76 <= loss/bound <= .85 for loss,bound in zip(read(run,key),ceilings))
# Also record all guardrail margins on the nominal replication in A-REPORT.md.
for run in ['fresh1','fresh2']:
    assert all(.76 <= loss/bound <= .85 for loss,bound in zip(read(run,'means'),limits[0]))
    print(run, 'nominal guardrail margins', [100*(1-x/b) for x,b in zip(read(run,'maxima'),limits[1])])
Path('A-STATUS.json').write_text(json.dumps(dict(status='ready_for_b',task_id=root.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['semantic encoding and paired phase interpolation','deterministic conditional diffusion inversion and reconstruction','Poisson pooled transcript measurements with switching capture','joint kinetic and instrument state smoothing'],wrong_controls_failed=4,strong_baseline_failed_regimes=nfail), indent=2)+'\n')
