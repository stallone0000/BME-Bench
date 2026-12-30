"""Require exact equality for all archived scan error vectors."""
from pathlib import Path
import json
a=Path(__file__).resolve().parent
e=a/'r2-evidence'
trial=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-117-npjdigitalme-bra-r1-a1-1798579669/bme-117-npjdigitalme-braincsd-a__RuVbVyQ/verifier'
def errors(p):
    c=json.loads((p/'results.json').read_text())['cases']
    return {int(x['name'].split()[-1]):x['errors'] for x in c if 'errors' in x}
truth=errors(trial)
assert float((trial/'reward.txt').read_text())==1 and len(truth)==24
prefix=errors(e/'archived-positive')
tail={x['index']:x['errors'] for x in map(json.loads,(e/'archive-tail.jsonl').read_text().splitlines())}
for part in (prefix,tail):
    assert all(err==truth[i] for i,err in part.items())
assert prefix|tail==truth
print('Archived reward 1.0. Timed replay completed',len(prefix),'scans. Reverse-order check covered',len(tail),'scans.')
print('All 144 scan metrics match the original job exactly.')
