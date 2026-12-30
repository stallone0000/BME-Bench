"""Freeze clinically distinct phantom budgets from a limits-blind search."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
task = here.parents[2] / 'tasks' / here.parent.name
source = (here / 'original.py').read_text()
rows = json.loads((here / 'pilot/results.json').read_text())['cases']
assert len(rows) == 12 and all(r['minimum'] >= 1 for r in rows)
table = ['# Frozen budgets by family in cold, hot, crossing, excess seconds order.', 'limits = {']
for row in rows:
    values = [round(x / .79, d) for x, d in zip(row['loss'], [4, 4, 3, 1])]
    assert min(values) > 0
    table.append(f'    "{row["family"]}": {values},')
table.append('}')
source = source.replace('limits = [[.67,.67,1.3,80.]]*12', '\n'.join(table))
source = source.replace('list(limits[i])','list(limits[name])')
(task / 'tests/phantoms.py').write_text(source)
