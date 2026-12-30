"""Verify control provenance against the captured trial and its original measurements."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
control=root/'a-controls/r0_winner'
trial=root.parents[1]/(control/'source.txt').read_text().splitlines()[0]
writes=[]
for entry in trial.read_text().splitlines():
    record=json.loads(entry)
    n=record['ordinal']
    body=record['payload']
    if n in [36,52]:
        data=body['item']['command'][-1]
        file=control/f'command_{n}.sh'
    elif n in [81,108]:
        data=body['input'].split('`')[1]
        file=control/f'patch_{n}.txt'
    else: continue
    assert file.read_bytes()==data.encode()
    print(file.name,hashlib.sha256(file.read_bytes()).hexdigest())
    writes.append(n)
assert writes==[36,52,81,108]
r=root/'results/r1'
original=json.loads((trial.parents[5]/'verifier/results.json').read_text())
rerun=json.loads((r/'archived.json').read_text())
assert original['counts']==rerun['counts']==dict(total=28,**{'pass':28,'fail':0})
def bycase(record):
    return {c['name']:c['metrics'] for c in record['cases'] if 'metrics' in c}
assert len(bycase(original))==12 and bycase(original)==bycase(rerun)
print('All reported metrics agree for all 12 cases in the original trial and archive replay.')
for name in ['archived','r0_winner']:
    hashes=(r/(name+'.log')).read_text().splitlines()[1:4]
    assert len(hashes)==3 and [len(line.split()[0]) for line in hashes]==[64]*3
    if name=='archived': expected=hashes
    else: assert hashes==expected
print('The three installed module hashes are identical on both tasks.')
d=json.loads((r/'r0_winner.json').read_text())
rows=[c for c in d['cases'] if 'metrics' in c]
assert len(rows)==12 and all(not c['passed'] for c in rows)
for c in rows:
    assert c['metrics']['target']>.570 and c['metrics']['interim']>.55
    assert c['errors']['coords']<=1e-9 and c['errors']['beams']<=2e-7
print('All 12 hardened cases fail final target and partial-dose limits even without the integer rule.')
