from summarize import *
import subprocess
s=subprocess.check_output(['python3','verify_summary.py'],text=True)
trial=next((out.parent/'harbor/repaired').glob('*/result.json'))
data=json.loads(trial.read_text())
assert data['reward_valid'] and data['verifier_result']['rewards']['reward']==1 and data['exception_info'] is None
assert json.loads((trial.parent/'verifier/results.json').read_text())['cases'][:-1]==read('dev1')[:-1]
assert len((out.parent/'geometry.log').read_text().splitlines())==25
for key in ['dev1','dev2','fresh1','fresh2']:
    assert read(key)[-1]['bytes']<3*2**30
for j,line in enumerate((task/'tests/metrics.py').read_text().splitlines()[6:8]):
    assert json.loads(line.split('array(')[1][:-1])==[x[j] for x in limits]
(root/'A-REPORT.md').write_text((out.parent/'intro.md').read_text()+s)
spec=json.loads((root/'seed_spec.json').read_text())
status={k:spec[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=spec['head_sha'],
 real_system_mechanisms=['Symmetric multiscale structural MRI registration with physical spectral regularization',
 'Differentiable trilinear resampling and stationary velocity integration',
 'Bidirectional anatomical label and landmark transport',
 'Tetrahedral orientation, log-volume, bending and inverse consistency checks'],
 wrong_controls_failed=4,strong_baseline_failed_regimes=sum(not r['passed'] for r in read('strong_competent_baseline')[1:13]))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
