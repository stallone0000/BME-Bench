"""Confirm exact correspondence to the recorded tool input and archive."""
import json
from pathlib import Path
import re
here = Path(__file__).resolve().parent
author = here.parents[1]
trial = Path(json.loads((author/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir'])
archive = author.parents[1]/'easy-pool'/(author.name+'__round-0')/'environment'
session, = (trial/'agent'/'sessions').rglob('*.jsonl')
count = 0
for record in session.read_text().splitlines():
    call = json.loads(record)['payload']
    if call.get("type") != "custom_tool_call" or "tools.apply_patch" not in call["input"]:
        continue
    for patch in re.findall(r'(\*\*\* Begin Patch.*?\*\*\* End Patch\n)',call['input'],re.S):
        path = Path(patch.splitlines()[1].split()[-1])
        assert (here/(path.stem+'.patch')).read_bytes() == patch.encode()
        old,new = [''.join(line[1:] for line in patch.splitlines(True)[3:-1]
                           if line[0] in (' ',sign)) for sign in '-+']
        original = (archive/path).read_bytes()
        assert original.count(old.encode()) == 1
        assert (here/path.name).read_bytes() == original.replace(old.encode(),new.encode())
        count += 1
assert count == 2
print("Both recorded patches reproduce the control files byte for byte.")
