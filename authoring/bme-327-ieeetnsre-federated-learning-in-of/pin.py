from pathlib import Path
from hashlib import sha256
import re,sys,ast
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
v=task/'tests/verify.py'
c=task/'environment/CONTRACT.md'
code=v.read_text()
doc=c.read_text()
for prefix,nums,index in [('LIMITS',sys.argv[1:7],0),('WORST',sys.argv[7:13],1)]:
    assert len(nums)==6
    code=re.sub('^'+prefix+' = .*$',prefix+' = np.array(['+', '.join(nums)+'])',code,flags=re.M)
    for label,x in zip(['Cold','Personal','Tracking','Roughness','Tail','Spread'],nums):
        line=next(l for l in doc.splitlines() if l.startswith('| '+label+' |'))
        fields=line.split('|')
        fields[3+index]=' '+x+' '
        doc=doc.replace(line,'|'.join(fields))
v.write_text(code)
c.write_text(doc)
public=sorted([*task.joinpath('environment').rglob('*'),task/'instruction.md',task/'task.toml'])
hashes=''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}\n' for p in public if p.is_file())
hand=a/'PUBLIC-HANDOFF.md'
hand.write_text(hand.read_text().split('```text')[0]+'```text\n'+hashes+'```\n')
