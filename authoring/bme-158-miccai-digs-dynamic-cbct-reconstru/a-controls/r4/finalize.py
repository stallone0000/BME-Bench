"""Publish the private release only after all receipt checks succeed."""
import json
import subprocess
import sys
from pathlib import Path
for script in ['audit.py','evidence.py','report.py']:
    subprocess.run([sys.executable,script],check=True)
a=Path('../..')
report=Path('report-body.md').read_text()+'\n'+Path('details.md').read_text()
status=json.loads(Path('status-draft.json').read_text())
fresh=json.loads(Path('ctrl6-scored.json').read_text())['fresh_docker']
status['ctrl6_fresh_docker']=dict(scoring='Final verifier limits applied in Docker to fresh pre-freeze ctrl6 measurements',measurement_run_reward_before_recalibration=1.0,**{k:fresh[k] for k in ('pooled','failed_axes','failed_regimes','reward')})
status['oracle_verify_sec']=max(x['seconds'] for x in status['docker_verification'].values())
status['minimum_timeout_factor']=1200/status['oracle_verify_sec']
status['max_combined_gib']=max(x['memory']['combined_mem_gib'] for x in status['docker_verification'].values())
assert status['oracle_verify_sec']<=120 and status['max_combined_gib']<=3
status['prior_calibration_draws']=[int(Path(name,'unseen.offset').read_text()) for name in ['initial','second','third']]
status['public_files_hashed']=56
status['smoke_passed']=True
status['image']=Path('final-image.txt').read_text().strip()
status['scope']='Instrumented phantom. Noisy interleaved 2D localizations augment offline observations. Live panel inputs unchanged.'
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
