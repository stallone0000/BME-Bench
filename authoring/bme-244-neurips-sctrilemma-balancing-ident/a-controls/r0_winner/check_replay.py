"""Verify the edit history, frozen prefix and resulting submitter source."""
import hashlib, json, subprocess, tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
task = here.parents[1].name
root = here.parents[3]
archive = root/'easy-pool'/(task+'__round-0')
job = root/'synth/harbor-jobs/bme-sol-bme-244-neurips-sctrilem-r0-a1-1798643109'
trial, = job.glob('*__iFJmyvy')
edits = []
for step in json.loads((trial/'agent/trajectory.json').read_text())['steps']:
    i = step['step_id']
    if i not in (11, 13, 21, 25, 31):
        continue
    source = step['tool_calls'][0]['arguments']['input']
    shell = source.split(chr(96))[1]
    assert '${' not in shell and '\\' not in shell.replace('\\\\','')
    shell = shell.replace('\\\\','\\')
    if i == 11:
        edit = shell.split('python3 /workspace')[0].replace('/tmp/intervene_body','intervene_body')
    elif i == 13:
        edit = shell.splitlines()[0]
    else:
        edit = 'python3 - '+shell.split('python3 - ')[1].split('\nPY\n')[0]+'\nPY'
    edits.append(edit+'\n')
assert ''.join(edits) == (here/'replay.sh').read_text()
with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp)/'panel/vae.py'
    target.parent.mkdir()
    target.write_bytes((archive/'environment/panel/vae.py').read_bytes())
    subprocess.run(['bash','-e',here/'replay.sh'],check=True,cwd=tmp)
    data = target.read_bytes()
    assert data == (here/'vae.py').read_bytes()
    assert data[:20907] == (root/'tasks'/task/'environment/panel/vae.py').read_bytes()[:20907]
    print('Matched trajectory steps 11, 13, 21, 25, 31, preserved prefix, SHA-256', hashlib.sha256(data).hexdigest())
