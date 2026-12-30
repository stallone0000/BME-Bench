"""Extract the workspace edits from the archived tool calls, excluding scratch tests."""
import json, sys, hashlib, re
from pathlib import Path
path=Path(sys.argv[1])
out=Path(__file__).parent
steps=json.loads(path.read_text())['steps']
(out/'trajectory.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path)+'\n')
blocks=['#!/bin/bash','set -eu','cd /workspace']
for i in (9,10,14,18,19,31,45,49,62,70,76,80,88,102,104,108,110,111):
    js=steps[i]['tool_calls'][0]['arguments']['input']
    assert js.count(chr(96))==2
    s=js.split(chr(96))[1]
    if i<=18:
        s=s[:s.rindex('\nEOF')+4]
    else:
        s=s[s.index("python3 - <<'PY'"):s.index('\nPY\n')+3]
    assert not re.search(r'\\.',s.replace('\\\\','')) and '${' not in s
    blocks.extend(['# step '+str(i),s.replace('\\\\','\\')])
(out/'install.sh').write_text('\n'.join(blocks)+'\n')
