import json,glob,re
from pathlib import Path
j=json.load(open(glob.glob('synth/harbor-jobs/*104*/*Zmtt6yy/agent/trajectory.json')[0]))
out = ['set -eu']
for step in j['steps']:
    if step['step_id'] not in (10,11,12,21,28,31,36,45,50,52,56,60,68,70,74,83,86,97):
        continue
    s=step['tool_calls'][0]['arguments']['input'].split(chr(96))[1]
    assert '${' not in s
    s=s.replace('\\\\','\\')
    s=re.sub(r'^cp models/registration.py /tmp/.*\n','',s)
    s=re.split(r'^OPENBLAS|^python3 smoke|^PYTHONDONT',s,flags=re.M)[0].strip()
    out.append('# step %s\n%s'%(step['step_id'],s))
Path(__file__).with_name('replay-edits.sh').write_text('\n'.join(out)+'\n')
