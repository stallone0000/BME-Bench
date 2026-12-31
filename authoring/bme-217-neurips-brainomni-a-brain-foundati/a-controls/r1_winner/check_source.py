"""Compare unescaped trajectory snippets to the executed commands in the original trace."""
from pathlib import Path
import json,shlex,hashlib
here=Path(__file__).resolve().parent
root=here.parents[3]
job=root/'synth/harbor-jobs/bme-sol-bme-217-neurips-brainomn-r1-a1-1798702936/bme-217-neurips-brainomni-a-brai__qPWmam6'
trace=job/'agent/trajectory.json'
assert hashlib.sha256(trace.read_bytes()).hexdigest()=='240a9123633c70e2d1d05db9b40a0d2931e872962515ffbda437dca57dabde05'
steps=json.loads(trace.read_text())['steps']
calls=[t['arguments']['input'] for s in steps for t in s.get('tool_calls',[])]
executed={}
for line in (job/'agent/codex.txt').read_text().splitlines():
    s=json.loads(line)
    t=s.get('item',{})
    if s['type']=='item.completed' and t['type']=='command_execution':
        executed[t['id']]=shlex.split(t['command'])[2]
for i,item in zip([3,6,12,15,18],[8,14,22,27,31]):
    snippet=(here/f'{i}.txt').read_text()
    assert calls[i].split('cmd:`')[1].split('`')[0]==snippet
    assert executed[f'item_{item}'].strip()==snippet.replace(r'\\n',r'\n').strip()
    print('match',i,item)
for n in ['spatial','codec']:
    src=(here/'../../r2/previous/environment'/(n+'.py')).read_bytes()
    assert src==(root/'easy-pool'/(here.parents[1].name+'__round-1')/'environment'/(n+'.py')).read_bytes()
    result=src.split(b'    # BEGIN EDIT\n')[0]+b'    # BEGIN EDIT\n'+(here/(n+'.inc')).read_bytes()+b'    # END EDIT\n'
    print(hashlib.sha256(result).hexdigest(),n+'.py')
assert (here/'original.json').read_bytes()==(job/'verifier/results.json').read_bytes()
