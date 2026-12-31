import ast, pathlib, re, hashlib
a=pathlib.Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
s=(t/'environment/CONTRACT.md').read_text()
assert s.count('BEGIN EDITABLE')==1 and '\nTABLE\n' not in s
limits={}
nodes=ast.parse((t/'tests/verify_b.py').read_text()).body
values={n.targets[0].id:ast.literal_eval(n.value) for n in nodes if isinstance(n,ast.Assign)}
for row in s.split('| Scope |')[1].strip().splitlines()[2:7]:
    group,*caps=row.strip('|').split('|')
    limits[group.strip().lower()]=list(map(float,caps))
assert limits==values['LIMITS']
m=(t/'environment/model.py').read_bytes()
assert hashlib.sha256(m[:values['PREFIX_LEN']]).hexdigest()==values['PREFIX_SHA256']
assert m[:values['PREFIX_LEN']]==(t/'tests/frozen_model.py').read_bytes()+b'    # BEGIN EDITABLE\n'
print('Matched every ceiling, marker and frozen decoder byte.')
