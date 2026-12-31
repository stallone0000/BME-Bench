"""Reconcile the final saved source with the Harbor transcript without executing solver commands."""
import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
repo=root.parents[1]
archive=repo/'easy-pool'/(root.name+'__round-0')
trial=repo/'synth/harbor-jobs/bme-sol-bme-299-npjdigitalme-onc-r0-a1-1798716851/bme-299-npjdigitalme-oncorag-gra__uQuJww4'
session,=(trial/'agent/sessions').rglob('*.jsonl')
events=[json.loads(line)['payload'] for line in session.open()]
listing=json.loads(events[90]['output'][1]['text'])['output']
starter=(archive/'environment/reranker.py').read_text()
assert starter==(repo/'tasks'/root.name/'environment/reranker.py').read_text()
source=''.join(starter.splitlines(True)[:64])+listing.rsplit('total ',1)[0]
assert len(source.encode())==15144
print('Source from archived starter and final displayed lines 65–390',len(source.encode()),'bytes')
edits=events[117]['input'].split("<<'PY'\n")[1].split('\nPY\n')[0].replace('\\\\','\\')
for node in ast.parse(edits).body:
    if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='replace':
        old,new=map(ast.literal_eval,node.value.args)
        source=source.replace(old,new)
assert source.encode()==(root/'a-controls/r0_winner/reranker.py').read_bytes()
print('All final transcript replacements applied. Exact match',hashlib.sha256(source.encode()).hexdigest())
assert json.loads((trial/'verifier/results.json').read_text())['reward']==1.0
print('Harbor Round 0 reward 1.0')
