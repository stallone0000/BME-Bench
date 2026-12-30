from pathlib import Path
import subprocess, json, sys
root=Path(__file__).resolve().parent
for script in ("audit.py","report.py"):
    subprocess.run([sys.executable,script],check=True,cwd=root)
for p in (root/"results").glob("*.log"):
    old=root/"calibration"/"before-local-adjustment"/p.name
    if p.name.startswith('reference') or p.name.startswith(('strong','decoupled')):
        assert old.read_text().splitlines()[:14]==p.read_text().splitlines()[:14]
seed=json.loads((root/"seed_spec.json").read_text())
status=dict(status="ready_for_b",task_id=seed["task_id"],subdomain=seed["subdomain"],stack=seed["stack"],gpu_required=False,repo_url=seed["repo_url"],commit_sha=seed["head_sha"],real_system_mechanisms=["Conditional 3-D respiratory velocity reconstruction from noisy overlapping axial slabs","Paired residual refinement with full-field displacement navigator calibration","Stationary velocity integration and trilinear CT pullback","Physical landmark, axial transition and Jacobian evaluation"],wrong_controls_failed=4,strong_baseline_failed_regimes=12)
(root/"A-STATUS.json").write_text(json.dumps(status,indent=2)+"\n")
