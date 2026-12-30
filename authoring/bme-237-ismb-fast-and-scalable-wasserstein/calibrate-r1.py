"""Freeze the pilot ceiling table for subsequent blind draws."""
from pathlib import Path
import json
a=Path(__file__).resolve().parent
t=a.parents[1]/"tasks"/a.name
dev=json.loads(next(l for l in (a/'logs-r1/calibration/pilot2.log').read_text().splitlines() if l.startswith('{')))
names=['Balanced','Broad blur','Dose overlap','Low depth','Sensitive slow','Resistant fast','Steep','High residue','Pool']
table=[[round(v/.805,5) for v in row] for row in dev['regimes']+[dev['pool']]]
from receipts import caps
assert caps == table
print('All 54 limits reproduce from development calibration only.')
