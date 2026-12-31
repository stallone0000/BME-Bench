"""Validate the on-disk evidence and generate a private status file."""
from report import a, base, oracle, runs, controls, groups, strong, hold, seed
import json
import subprocess
repo=a/'upstream-repo'
head=subprocess.check_output(['git','-c','safe.directory='+str(repo.resolve()),'-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert head==seed['head_sha']
assert (base/'diagnostics').read_text().startswith('Interface OK')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=head,
            real_system_mechanisms=[
                'Voxelwise conservative 3D reaction-diffusion with tissue-dependent flux and a Gaussian source',
                'Joint structural MRI and shifted nonlinear PET inversion with two-sided censoring',
                'Upstream segmentation loss refinement and normalized-time infiltration forecasts'],
            wrong_controls_failed=sum(runs[n]['reward']==0 for n in controls),
            strong_baseline_failed_regimes=groups(strong),
            oracle_checks_passed=hold['counts']['pass'],docker_oracle_runs=len(oracle),
            oracle_max_seconds=max(runs[n]['elapsed_sec'] for n in oracle),
            oracle_max_rss_mib=max(runs[n]['peak_rss_mib'] for n in oracle),
            stress_seed=3033039455,
            stress_pooled_headroom_pct={k:v['pooled_headroom_pct'] for k,v in hold['pooled_summary'].items()},
            stress_group_lock_headroom_pct=round(100*(1-hold['max_group_ratio']),2))
print(json.dumps(status,indent=2))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
