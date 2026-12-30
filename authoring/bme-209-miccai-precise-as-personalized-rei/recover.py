import json, re
from pathlib import Path
a=Path(__file__).resolve().parent
dest=a/'a-controls/r1_winner'
trial=json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]
assert trial['reward']==1
trace,=Path(trial['trial_dir']).glob('agent/sessions/*/*/*/*.jsonl')
count=0
for line in trace.read_text().splitlines():
    p=json.loads(line)['payload']
    if p.get('type')!='custom_tool_call': continue
    src=p['input']
    for mode, name, body in re.findall(r"cat (>>?) afa/(\w+\.py) <<'PY'\n(.*?)\nPY(?:\n|`)",src,re.S):
        with (dest/name).open('a' if mode=='>>' else 'w') as f: f.write(body+'\n')
        count+=1
    if 'sed -i' in src:
        code=(dest/'exam.py').read_text()
        for before, after in re.findall('s/([^/]+)/([^/]+)/',src.splitlines()[0]):
            assert before in code
            code=code.replace(before,after)
        (dest/'exam.py').write_text(code)
        count+=1
    if 'tools.apply_patch' in src:
        name=src.split('*** Update File: /workspace/afa/')[1].splitlines()[0]
        code=(dest/name).read_text()
        for hunk in src.split('*** End Patch')[0].split('@@\n')[1:]:
            before=''.join(s[1:] for s in hunk.splitlines(True) if s[0]!='+')
            after=''.join(s[1:] for s in hunk.splitlines(True) if s[0]!='-')
            assert code.count(before)==1
            code=code.replace(before,after)
        (dest/name).write_text(code)
        count+=1
assert count==5
