from pathlib import Path
import ast,hashlib,tomllib
a=Path(__file__).resolve().parent
root=a.parents[1]
t=root/'tasks'/a.name
ref=root/'easy-pool'/(a.name+'__round-1')
g=ast.parse((t/'tests/grade.py').read_text())
names={'EXPECTED_FILE_HASHES','STARTER_DATAPATH_SRC','STARTER_RUN_PARAM_SRC'}
v={n.targets[0].id:ast.literal_eval(n.value) for n in g.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names}
env=t/'environment'
for name,h in v['EXPECTED_FILE_HASHES'].items():
    b=(env/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    assert b==(ref/'environment'/name).read_bytes()
    print(name,'unchanged')
for name,key in [('DataPath.py','STARTER_DATAPATH_SRC'),('run_parameter_images.py','STARTER_RUN_PARAM_SRC')]:
    assert ast.dump(ast.parse((env/name).read_text()))==ast.dump(ast.parse(v[key]))
    print(name,'matches verifier syntax reference')
for p in sorted((a/'a-controls/probe').iterdir()):
    if (t/'solution'/p.name).is_file():
        assert p.read_bytes()==(t/'solution'/p.name).read_bytes()
for name in ['standalone.py','solve.sh']:
    assert (a/'a-controls/bypass_check'/name).read_bytes()==(a/'a-controls/standalone_bypass'/name).read_bytes()
print('private probe implementations match')
assert not (t/'tests/Dockerfile').exists()
assert (env/'Dockerfile').read_text().startswith('FROM bmebench-base-physics-robotics:arm64\n')
assert len(list(env.iterdir()))==10
assert not any(p.is_symlink() for p in t.rglob('*'))
print('environment clean')
