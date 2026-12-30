import report as proof
import json
from pathlib import Path
assert all(proof.score(x)==0 for x in proof.controls)
assert all(15<=value<=24 for k in proof.runs for value in proof.margins(proof.row(k+'1',12),proof.caps[0]))
seed=proof.seed
status=dict(status="ready_for_b",task_id=seed["task_id"],subdomain=seed["subdomain"],
            stack=seed["stack"],gpu_required=False,repo_url=seed["repo_url"],commit_sha=seed["head_sha"],
            real_system_mechanisms=["Masked per-electrode EMG patch reconstruction with channel-reset rotary attention",
                                    "Calibrated fractional-delay muscle propagation and nonstationary movement and electrical pickup",
                                    "Joint inversion of partial raw and nonlinear companion streams under an encoder budget"],
            wrong_controls_failed=len(proof.controls),strong_baseline_failed_regimes=proof.num(proof.strong))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
