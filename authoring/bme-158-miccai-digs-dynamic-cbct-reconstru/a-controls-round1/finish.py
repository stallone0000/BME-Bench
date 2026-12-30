"""Verify the release evidence before publishing the private status."""
import json, hashlib, subprocess, sys, tomllib
from pathlib import Path
c=Path(__file__).resolve().parent
a=c.parent
t=a.parents[1]/'tasks'/a.name
runs=['scored-'+name for name in ('dev','independent','confirmation','validation','blind','holdout')]
subprocess.run([sys.executable,str(c/'public_audit.py')],check=True)
subprocess.run([sys.executable,str(c/'report.py'),*runs],check=True)
for root,manifest in [(c,'control-inputs.sha256'),(c/'r0_winner','SHA256SUMS'),(c/'calibrated_winner','SHA256SUMS')]:
    subprocess.run(['sha256sum','-c',manifest],check=True,cwd=root)
data=json.loads((c/'metrics.json').read_text())
assert all(len(d['scores'])==6 for k,d in data.items() if k.startswith('oracle/'))
assert (c/'smoke-scored.log').read_text().count('ALL PUBLIC SMOKE CHECKS PASSED.')==1
assert 'Exact prefix replay on every view' in (c/'smoke-scored.log').read_text()
assert json.loads((c/'r0_winner/archived_results.json').read_text())['reward']==1.
assert all(d['reward']==0.0 for k,d in data.items() if not k.startswith('oracle/'))
oracle={k:d for k,d in data.items() if k.startswith('oracle/')}
budget=tomllib.loads((t/'task.toml').read_text())['verifier']['timeout_sec']
ranges={}
for run,d in oracle.items():
    margins=[x[key] for x in d['scores'].values() for key in ('mean_margin','worst_margin')]
    ranges[run]=[round(min(margins),3),round(max(margins),3)]
binding=[min(d['scores'][axis][key] for d in oracle.values()) for axis in next(iter(oracle.values()))['scores'] for key in ('mean_margin','worst_margin')]
speed=budget/max(d['wall'] for d in oracle.values())
print('ranges',ranges,'binding',min(binding),max(binding),'wall factor',speed)
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T02_BIIP_TECH',stack='imaging-gpu',gpu_required=True,
    repo_url='https://github.com/yuliang-huang/digs',commit_sha='575539cdb5b36592a2f1a26dceabebb723b02996',
    real_system_mechanisms=['Causal dual-lag flat-panel readout with motion telemetry and spectral switching','CUDA Gaussian cone-beam rendering and voxelization','Continuous FFD with covariance transport and nonfolding gates','Independent held-out imaging and tracking'],
    wrong_controls_failed=5,strong_baseline_failed_regimes=data['strong_competent_baseline/scored']['numeric_failures'],
    r0_winner_reward=data['r0_winner/scored']['reward'],winner_failed_regimes=data['r0_winner/scored']['numeric_failures'],
    oracle_rewards={k:d['reward'] for k,d in oracle.items()},validation_seed_offset=int((c/'independent-offset').read_text()),
    oracle_headroom_pct_by_suite=ranges,binding_headroom_pct=[round(min(binding),3),round(max(binding),3)],
    minimum_runtime_factor=round(speed,4),timeout_sec=budget,
    confirmation_offset=int((c/'confirmation-offset').read_text()),blind_panel_offset=int((c/'blind-offset').read_text()),
    additional_calibrated_winner_reward=json.loads((c/'crosscheck.json').read_text())['runs']['calibrated_winner/locked']['release_reward'],
    fresh_holdout_offset=int((c/'holdout-offset').read_text()),
    private_receipts='a-controls/metrics.json',public_manifest_sha256=hashlib.sha256((a/'PUBLIC-HANDOFF.md').read_bytes()).hexdigest(),
    report='A-REPORT.md')
if '--publish' in sys.argv:
    assert speed>=4 and min(binding)>=15 and max(binding)<=24
    assert (c/'cleanup.log').is_file()
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
