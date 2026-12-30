"""Verify exact command extraction and score equality against the winning trial."""
from pathlib import Path
import json,hashlib
a=Path(__file__).resolve().parents[1]
trial=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-246-icml-scalable-si-r0-a1-1798643704/bme-246-icml-scalable-single-cel__h2rrSm2'
control=a/'a-controls/r0_winner'
session, = trial.glob('agent/sessions/*/*/*/*jsonl')
cmds=[]
for line in session.read_text().splitlines():
    payload=json.loads(line)['payload']
    if payload.get('type')!='custom_tool_call': continue
    js=payload['input']
    if 'reconstruction.py' in js:
        assert js.count(chr(96))==2
        cmds.append(js.split(chr(96))[1].replace('\\\\','\\'))
assert len(cmds)==3
assert (control/'replay.sh').read_text()=='set -eu\n'+'\n'.join(cmds)+'\n'
for f in ('nnets.py','reconstruction.py'):
    assert (control/f).read_bytes()==(a/'r1'/f).read_bytes()
def score(path):
    r=json.loads(path.read_text())
    assert r['reward']==1 and r['counts']['pass']==32
    return {c['name']:c['metrics'] for c in r['cases'] if c['name'].startswith(('R','pooled_'))}
real=score(trial/'verifier/results.json')
assert len(real)==18 and real==score(a/'r1/replayed.json')
print('PASS. Three extracted commands, both installed files and all 18 replay score dictionaries match.')
