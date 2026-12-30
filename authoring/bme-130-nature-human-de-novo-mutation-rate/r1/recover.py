"""Reconstruct the submitted source by applying the two recorded hunks to the archived files."""
from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parents[1]
root=base.parents[1]
dest=base/'a-controls/r0_winner'
trial=root/'synth/harbor-jobs/bme-sol-bme-130-nature-human-de--r0-a1-1798578848/bme-130-nature-human-de-novo-mut__tbP3LLs'
assert (trial/'verifier/reward.txt').read_text().strip()=='1.0'
session,=(trial/'agent/sessions').rglob('*.jsonl')
for s in session.read_text().splitlines():
    record=json.loads(s)['payload']
    call=record.get('input','')
    if 'tools.apply_patch(' not in call: continue
    patch=json.JSONDecoder().raw_decode(call.split('tools.apply_patch(')[1])[0]
    name=patch.splitlines()[1].split('/')[-1]
    lines=patch.splitlines(keepends=True)[3:-1]
    src=(root/'easy-pool'/(base.name+'__round-0')/'environment'/name).read_text()
    old,new=[''.join(l[1:] for l in lines if l[0] in (' ',sign)) for sign in '-+']
    assert src.count(old)==1
    output=src.replace(old,new)
    (dest/name).write_text(output)
    (dest/(name+'.patch')).write_text(patch+'\n')
    print(record['call_id'],name,hashlib.sha256(output.encode()).hexdigest(),len(output))
