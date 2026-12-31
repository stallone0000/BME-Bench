"""Synchronize only ceilings and the contract digest in the frozen grader."""
import hashlib
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
task = here.parents[1]/'tasks'/here.name
contract = task/'environment/CONTRACT.md'
grader = task/'tests/run_grader.py'
bounds = json.loads((here/'limits.json').read_text())
source = grader.read_text()
lines = contract.read_text().rstrip().splitlines()
for i, (metric, (pooled, single)) in enumerate(bounds.items()):
    lines[i-5] = '|'.join(lines[i-5].split('|')[:2])+f'| {pooled} | {single} |'
    limits = iter([pooled, single])
    source,count = re.subn(f'    "{metric}": [0-9.]+,', lambda _: f'    "{metric}": {next(limits)},',source)
    assert count == 2
contract.write_text('\n'.join(lines)+'\n')
sha = hashlib.sha256(contract.read_bytes()).hexdigest()
grader.write_text(re.sub(r'"CONTRACT.md": "[a-f0-9]{64}"',f'"CONTRACT.md": "{sha}"',source))
