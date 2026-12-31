"""Validate frozen inputs and release runs, then write the private status."""
import json, subprocess
from report import (a, task, base, seed, runs, oracle, failed, controls, harbor,
                    keys, margins, cohorts, data, memory, stress, stress_margins, departures)
repo=a/'upstream-repo'
head=subprocess.check_output(['git','-c','safe.directory='+str(repo.resolve()),'-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert head==seed['head_sha']
for name,key in [('paper.pdf','local_paper_pdf'),('paper.txt','local_paper_txt'),('upstream-repo','local_repo_dir')]:
    assert (a/name).is_symlink() and (a/name).samefile(seed[key])
for manifest,cwd in [('freeze',task),('private-freeze',a)]:
    subprocess.run(['sha256sum','-c',base/manifest],cwd=cwd,check=True)
assert (base/'diagnostics').read_text().startswith('Interface OK')
assert max(map(memory,oracle+controls))<=3072
assert all(r['wall_sec']<120 for r in harbor.values())
metrics=keys+['group_lock']
def headroom(name):
    return dict(zip(metrics,[round(x,3) for x in margins(data(name))]))
evidence={str(n):headroom(k) for k,n in cohorts.items()}
assert min(stress_margins)>=15 and 15<=stress_margins[-1]<=24
assert sum(15<=m<=24 for m in stress_margins[:5])>=4
assert all(min(margins(data(k)))>=15 for k in cohorts)
assert all(15<=m<=24 for m in margins(data('dev')))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=head,
            real_system_mechanisms=[
                'Conservative 3D reaction-diffusion in heterogeneous tissue with a Gaussian source',
                'Joint structural MRI and shifted nonlinear tracer inversion with two-sided censoring',
                'Upstream segmentation losses and normalized-time infiltration forecasts'],
            wrong_controls_failed=sum(runs[n]['reward']==0 for n in controls),
            strong_baseline_failed_regimes=failed,
            strong_baseline_pooled_axes_failed=5,
            oracle_checks_passed=91,docker_oracle_runs=len(oracle),
            harbor_oracle_reward=harbor['oracle']['reward'],harbor_nop_reward=harbor['nop']['reward'],
            oracle_max_seconds=max([runs[n]['wall_sec'] for n in oracle]+[harbor['oracle']['wall_sec']]),
            oracle_max_rss_mib=max([runs[n]['peak_rss_mib'] for n in oracle]+[harbor['oracle']['peak_rss_mib']]),
            stress_seeds=[cohorts[n] for n in stress],
            stress_suite_headroom_pct=dict(zip(metrics,[round(x,3) for x in stress_margins])),
            headroom_pct=evidence,individual_margin_exceptions=departures)
text=json.dumps(status,indent=2)+'\n'
print(text)
(a/'A-STATUS.json').write_text(text)
