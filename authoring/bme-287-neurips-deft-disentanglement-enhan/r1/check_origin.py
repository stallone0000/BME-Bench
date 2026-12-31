"""Static comparison with the writes in the archived solver trajectory."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
jobs=here.parents[2]/'synth/harbor-jobs'
path,=jobs.glob('*287*1798710097/*__RXGofUz/agent/trajectory.json')
steps={s['step_id']:s for s in json.loads(path.read_text())['steps']}
for i in (10,19,24,30,40,45):
    source=steps[i]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace('\\\\','\\')
    if i==10:
        source=source.split('\npython3 smoke.py')[0]
    else:
        start="python3 - <<'PY'\n"
        source=start+source.split(start)[1].split('\nPY\n')[0]+'\nPY\n'
    assert source==(here/f'{i}.txt').read_text()
txt=steps[43]['observation']['results'][0]['content']
assert json.loads(txt[txt.index('{'):])['output']==(here/'step43.py').read_text()
print('Reconstruction writes match trial RXGofUz. The step 43 listing matches exactly.')
