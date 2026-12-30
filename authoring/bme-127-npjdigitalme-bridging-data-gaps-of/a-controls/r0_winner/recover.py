"""Replay the file-writing portions of the archived trial, in order."""
import json,sys
from pathlib import Path
steps=json.loads(Path(sys.argv[1]).read_text())['steps']
for i in [9,10,19,28,29,36,38,43,45,53,54,56,73]:
    s=steps[i]['tool_calls'][0]['arguments']['input'].split("PY'\n")[1].split('\nPY')[0].replace('\\\\','\\')
    if i in (9,10):
        Path('models/replay.py' if i==9 else 'dataset/replay.py').write_text(s+'\n')
    else:
        exec(s.split('p.write_text(s)')[0]+'p.write_text(s)')
