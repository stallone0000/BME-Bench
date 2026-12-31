import math
import subprocess
from pathlib import Path

SEED = 144709
POOL = (.596, .121, .0516, .120, .0468, 15.56)
CAP = (.688, .147, .0638, .142, .059, 15.91)
trial = subprocess.run(["./rig", str(SEED)], stdout=subprocess.PIPE, text=True)
if trial.returncode:
    print("Protocol, process or physical violation", trial.returncode)
    raise SystemExit(0)
rows = [list(map(float, line.split())) for line in trial.stdout.splitlines()]
if len(rows) != 12 or any(len(row) != 6 or not all(map(math.isfinite, row)) for row in rows):
    raise SystemExit(1)
pooled = [sum(col)/len(col) for col in zip(*rows)]
ok = True
for index, row in enumerate([*rows, pooled]):
    limits = POOL if index == len(rows) else CAP
    missed = [k+1 for k in range(6) if row[k] > limits[k]]
    print(index, *row, "miss", missed)
    ok &= not missed
if ok:
    Path("/logs/verifier/reward.txt").write_text("1.0\n")
