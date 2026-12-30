"""Run against the archived starter. Only replay the file edits, in order."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[4]
trajectory = next(root.glob('synth/harbor-jobs/*115*confo*r0-a1-1798575083/*/agent/trajectory.json'))
steps = json.loads(trajectory.read_text())['steps']
script = ['set -eu','cd /workspace']
for i in [9,16,23,28,31,36,40,44,49,57,59,64,71]:
    edit = steps[i]['tool_calls'][0]['arguments']['input'].split('`')[1].split('OPENBLAS_NUM_THREADS=')[0]
    edit = edit.replace('\\\\','\\')
    assert '\\' not in edit.replace('\\n','').replace('\\t','') and '${' not in edit
    script.append(edit)
Path(__file__).with_name('replay.sh').write_text('\n'.join(script))
