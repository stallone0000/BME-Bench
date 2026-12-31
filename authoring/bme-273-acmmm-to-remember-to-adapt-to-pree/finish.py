from report import *
for k in ('dev1','dev2','fresh1','fresh2'):
    for row,limits in zip(summary(k),[pool,cap]):
        assert all(15<=headroom(z,l)<=24 for z,l in zip(row,limits))
    assert int(log(k)[-1]) < 3*1024**3
main()
seed=json.loads((a/'seed_spec.json').read_text())
x,rows=metrics('strong_competent_baseline')
status=dict(status='ready_for_b',task_id=a.name,subdomain='T08_BSWS',stack='neuro-signal',gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
                'Spatial RGB optical density demixing for contactless pulse readout',
                'Source-free calibration across recurring camera domains',
                'Temporal and spectral uncertainty with grouped Fisher protection',
                'Gradient conflict rejection on spatial crops and moving teacher',
                'Blind exposure pulse gain, interference and Hann spectrum verification'],
            wrong_controls_failed=4,strong_baseline_failed_regimes=sum(any(z>l for z,l in zip(row,cap)) for row in rows))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
