from pathlib import Path
import sys, json, shlex, hashlib
src=Path(sys.argv[1])/'agent/codex.txt'
out=Path('a-controls/r1_winner')
items=[9,12,14,26,32,43,52,55,58,63]
cmds={}
for line in src.read_text().splitlines():
    if line.startswith('{'):
        d=json.loads(line)
        item=d.get('item',{})
        if d['type']=='item.completed' and 'command' in item:
            i=int(item['id'][5:])
            if i in items:
                print(i,item['exit_code'],item.get('aggregated_output','')[-220:])
                cmds[i]=shlex.split(item['command'])[2]
assert list(cmds)==items
(out/'source.txt').write_text(str(src)+'\n'+hashlib.sha256(src.read_bytes()).hexdigest()+'\n')
for i,c in cmds.items():
    (out/f'command_{i}.sh').write_text(c+'\n')
