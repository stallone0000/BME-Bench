import json
from pathlib import Path
a=Path(__file__).resolve().parents[1]
w=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-246-icml-scalable-si-r1-a1-1798703118/bme-246-icml-scalable-single-cel__CCCzFuZ'
session,=w.glob('agent/sessions/*/*/*/*jsonl')
cmds=[]
for i,line in enumerate(session.read_text().splitlines()):
    if i in [46,55,77,145,192,269]:
        js=json.loads(line)['payload']['input']
        assert js.count(chr(96))==2
        cmd=js.split(chr(96))[1].replace('\\\\','\\')
        cmds.append(cmd.split('\npython3 smoke.py')[0].split('\npython3 .')[0])
(a/'a-controls/r1_winner/replay.sh').write_text('set -eu\n'+'\n'.join(cmds)+'\n')
