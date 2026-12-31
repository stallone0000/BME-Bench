import json,hashlib
from pathlib import Path
a=Path(__file__).resolve().parents[1]
job=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-244-neurips-sctrilem-r1-a1-1798718674/bme-244-neurips-sctrilemma-balan__LNcvrYh'
r=a/'r2/r1_winner-archived'
w=a/'a-controls/r1_winner'
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
x=json.loads((job/'verifier/results.json').read_text())
y=json.loads((r/'results.json').read_text())
assert x['cohort_scores']==y['cohort_scores'] and len(y['cohort_scores'])==24 and x['reward']==y['reward']==1
assert digest(w/'vae.py')+'  panel/vae.py' in (r/'run.log').read_text()
(w/'replay.json').write_text(json.dumps(dict(trajectory_sha256=digest(job/'agent/trajectory.json'),steps=[11,21,27,40,42,50],sha256=digest(w/'vae.py'),trial=job.name,original_results_sha256=digest(job/'verifier/results.json'),archive_replay_sha256=digest(r/'results.json'),matched_cohorts=24,matched_scores=120,archived_reward=1.),indent=2)+'\n')
