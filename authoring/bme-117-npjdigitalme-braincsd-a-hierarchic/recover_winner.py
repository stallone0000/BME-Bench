"""Replay only the submitted source writes from the archived successful session."""
import json,re
from pathlib import Path
a=Path(__file__).resolve().parent
p=next((a.parents[1]/'synth/harbor-jobs/bme-sol-bme-117-npjdigitalme-bra-r0-a1-1798575201').glob('*/agent/sessions/*/*/*/*.jsonl'))
steps=[json.loads(l)['payload'] for l in p.read_text().splitlines()]
files={k:v for k,v in re.findall(r"cat > (?:/workspace/)?(\w+\.py) <<'PY'\n(.*?)\nPY\n",steps[72]['input'],re.S)}
assert sorted(files)==['Connect_gen.py','Connect_gen_f.py','recovery.py'],files.keys()
for i in [149,156,165,217]:
    for patch in re.findall(r'apply_patch\(`\*\*\* Begin Patch\n(.*?)\n\*\*\* End Patch`',steps[i]['input'],re.S):
        for name,chunk in re.findall(r'\*\*\* Update File: /workspace/(\w+\.py)\n(.*?)(?=\*\*\* Update File: |\Z)',patch,re.S):
            lines=files[name].split('\n')
            pos=0
            for hunk in re.split('^@@.*?\n',chunk,flags=re.M)[1:]:
                old=[l[1:] for l in hunk.splitlines() if not l.startswith('+')]
                new=[l[1:] for l in hunk.splitlines() if not l.startswith('-')]
                j=next(j for j in range(pos,len(lines)) if lines[j:j+len(old)]==old)
                lines[j:j+len(old)]=new
                pos=j+len(new)
            print(i,name,len(lines))
            files[name]='\n'.join(lines)
for name,body in files.items():
    (a/'a-controls/r0_winner'/name).write_text(body+'\n')
