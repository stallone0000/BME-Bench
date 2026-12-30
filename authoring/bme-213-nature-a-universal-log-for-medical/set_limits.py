"""Apply the declared pair of limits in both the contract and verifier."""
from pathlib import Path
import re
import sys

task = Path('../../tasks') / Path.cwd().name
contract = task/'environment/CONTRACT.md'
verifier = task/'tests/verify.py'
limits = sys.argv[1:]
assert len(limits) == 10
text = contract.read_text()
code = verifier.read_text()
for i, metric in enumerate(('Trace', 'Slope', 'Timing', 'Contour', 'Overlay')):
    old = next(l for l in text.splitlines() if l.startswith('|'+metric+'|'))
    prefix, left, right, _ = old.rsplit('|', 3)
    new = (limits[i], limits[i+5])
    assert 0 < float(new[0]) < float(new[1])
    text = text.replace(old, '|'.join((prefix, *new, '')))
    for before, after in zip((left, right), new):
        fragment = f'"{metric.lower()}": {before},'
        assert code.count(fragment) == 1
        code = code.replace(fragment, f'"{metric.lower()}": {after},')
contract.write_text(text)
verifier.write_text(code)
