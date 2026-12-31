import json,sys,pathlib,ast
src=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2])
s=(pathlib.Path(sys.argv[3])/'panel/vae.py').read_text()
for step in json.loads(src.read_text())['steps']:
    i=step['step_id']
    if i not in (11,21,27,40,42,50):continue
    code=step['tool_calls'][0]['arguments']['input'].split('cmd:`')[1].split('`')[0].replace('\\\\','\\')
    if i==11:
        s=s.split('        """Return (denoised fractions')[0]+code.split("<<'PY'\n")[1].split('\nPY\n')[0]+'\n'
    else:
        changes=code.split("s=p.read_text()")[1].split('p.write_text(s)')[0]
        print(i,changes[:45])
        for statement in ast.parse('s=s'+changes).body:
            assert isinstance(statement,ast.Assign) and statement.targets[0].id in ('s','a','b')
            assert all(isinstance(c.func,ast.Attribute) and c.func.attr in ('replace','index') for c in ast.walk(statement) if isinstance(c,ast.Call))
            exec(compile(ast.Module([statement],type_ignores=[]),'edits','exec'))
(out/'vae.py').write_text(s)
