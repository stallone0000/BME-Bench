"""Reconstruct the submitted source from the last complete printout and subsequent edits."""
import json,sys,hashlib
from pathlib import Path
steps={s['step_id']:s for s in json.loads(Path(sys.argv[1]).read_text())['steps']}
src=steps[50]['observation']['results'][0]['content'].split('Output:\n')[1].strip()+'\n'
i=src.index('import numpy as np',1)
files={'perception.py':src[:i],'selection.py':src[i:]}
for k in [57,63]:
    patch=steps[k]['tool_calls'][0]['arguments']['input'].split('*** End Patch')[0]
    for part in patch.split('*** Update File: /workspace/')[1:]:
        f,*blocks=part.split('\n@@\n')
        for block in blocks:
            rows=block.splitlines()
            def extract(sign):
                return ''.join(r[1:]+'\n' for r in rows if r[0] in ' '+sign)
            before,after=extract('-'),extract('+')
            assert files[f].count(before)==1
            files[f]=files[f].replace(before,after)
for f,s in files.items():
    (Path('a-controls/r0_winner')/f).write_text(s)
    print(f,hashlib.sha256(s.encode()).hexdigest())
