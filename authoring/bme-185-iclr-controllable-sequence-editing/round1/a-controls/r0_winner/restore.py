"""Replay only the five reviewed source edits, excluding smoke/benchmark commands."""
from pathlib import Path
import json, re, shutil, subprocess
root = Path(__file__).resolve().parent
job = next(Path('synth/harbor-jobs/bme-sol-bme-185-iclr-controllabl-r0-a1-1798611516').glob('*__wEjxUqk'))
session = next(job.glob('agent/sessions/**/*.jsonl'))
commands = [p['command'][2] for l in session.read_text().splitlines()
            if (p:=json.loads(l)['payload'].get('item',{})).get('type')=='CommandExecution']
assert len(commands) == 17
shutil.copyfile('easy-pool/bme-185-iclr-controllable-sequence-editing__round-0/environment/model.py',root/'model.py')
for i in (4,7,10,11,16):
    patch = re.search("python3 - <<'PY'\n(.*?)\nPY\n", commands[i], re.S)[1]
    subprocess.run(['python3','-c',patch.partition("cache = Path('__pycache__')")[0]],cwd=root,check=True)
    if i==4:
        helper = commands[i].split("cat > lab_reconstruction.py <<'PY'\n")[1].split('\nPY\n')[0]
        (root/'lab_reconstruction.py').write_text(helper+'\n')
