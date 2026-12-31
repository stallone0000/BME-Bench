from pathlib import Path
import json,re,ast,collections,subprocess
seed=json.loads(Path('seed_spec.json').read_text())
body=subprocess.check_output(['python3','report.py'],text=True)
f=Path('results/strong_competent_baseline').read_text()
pairs=ast.literal_eval(f.split('regime failures ')[1].splitlines()[0])
failed=len(set(x for x,y in pairs))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Seeded 3D branch tracing with local aperture selection and revisit suppression','Anisotropic dual-phase partial volume and contrast inference','Gaussian fusion with seed-connected lumen and physical surface verification'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed,strong_baseline_multi_axis_regimes=sum(n>=2 for n in collections.Counter(i for i,j in pairs).values()))
Path('A-REPORT.md').write_text(Path('overview.md').read_text()+body+Path('conclusions.md').read_text())
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
