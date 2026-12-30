import json
from pathlib import Path
p=next(Path("jobs").glob("native-*"))
def load(path):
    return json.loads(path.read_text())
assert load(p/"lock.json")["harbor"]["version"]=="0.28.0"
stats=load(p/"result.json")["stats"]
assert stats["n_completed_trials"]==1 and stats["n_errored_trials"]==0
trial=next(p.glob("bme-*"))
res=load(trial/"result.json")
assert res["exception_info"] is None and res["verifier_result"]["rewards"]["reward"]==1
v=trial/"verifier"
assert float((v/"reward.txt").read_text())==1
cases=load(v/"results.json")["cases"]
assert cases[:-1]==load(Path("dev1/verifier/results.json"))["cases"][:-1]
assert len(cases)==356 and all(c["pass"] for c in cases)
print(trial)
print(cases[-1])
Path('native.md').write_text(f"""## Native Harbor 0.28.0

Job {p.name} in r2final/jobs completed the oracle trial with zero Harbor errors, no exception and reward 1.0. All 356 checks passed. All 355 non-resource records matched the final offline development run exactly. The verifier monitor recorded {cases[-1]['seconds']:.2f} seconds and {cases[-1]['peak_bytes']/2**20:.1f} MiB peak sampled RSS.
""")
