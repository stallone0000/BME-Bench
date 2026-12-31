"""Compare re-created outputs on the first three original preparations."""
from pathlib import Path
from hashlib import sha256
import sys, ast, json
root = Path(__file__).resolve().parent
job = Path(sys.argv[1])
results = json.loads((job / 'verifier/results.json').read_text())
cases = [c for c in results['cases'] if 'drive' in c]
lines = (root / 'replay.log').read_text().splitlines()[1:]
assert len(lines) == 3 and results['reward'] == 1
for line, case in zip(lines,cases):
    metrics = ast.literal_eval(line)
    assert len(metrics) == 5
    assert all(round(v,7)==case[k] for k,v in metrics.items())
print("Original", job.name, "reward", results["reward"])
print("Replayed first three studies, 15/15 scores identical to logged precision.")
for p in [job/'agent/codex.txt',root/'edits.sh', *sorted((root.parent/'a-controls/r0_winner').glob('*.py'))]:
    print(sha256(p.read_bytes()).hexdigest(),p.name)
