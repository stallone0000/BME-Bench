from pathlib import Path
import ast,json,hashlib
here=Path.cwd()
task=here.parents[1]/'tasks'/here.name
def classes(file):
    return {x.name:ast.dump(x) for x in ast.parse(file.read_text()).body if isinstance(x,ast.ClassDef)}
orig=classes(Path('upstream-repo/models/DBConformer.py'))
copy=classes(task/'environment/blocks.py')
matches=[k for k,v in copy.items() if orig.get(k)==v]
print('identical model classes',matches)
assert len(matches)>=9
def helper(path):
    f=next(x for x in ast.parse(path.read_text()).body if getattr(x,'name',None)=='EA_online')
    return [ast.dump(y) for y in f.body[1:]]
assert helper(Path('upstream-repo/utils/alg_utils.py'))==helper(task/'environment/alignment.py')
assert (task/'environment/blocks.py').read_bytes()==(task/'tests/trusted.py').read_bytes()
for n,control in [('weighted','strong_competent_baseline'),('strong','winner')]:
    for f in ('alignment.py','decoder.py'):
        assert Path('a-controls/r3',control,f).read_bytes()==Path('b-controls/r2/corrected',n,f).read_bytes()
for path in Path('results/r3').glob('harbor/v3/*/verifier/results.json'):
    result=json.loads(path.read_text())
    trial=json.loads((path.parents[1]/'result.json').read_text())
    print(path,trial['exception_info'],trial['verifier_result'],trial['verifier'],result['counts'])
    assert trial['exception_info'] is None
    assert result['cases']==json.loads(Path('results/r3/v3_dev1/results.json').read_text())['cases']
for name in ('dev1','fresh1','strong_competent_baseline','winner','decoupled_or_static'):
    a,b=[json.loads(Path('results/r3',prefix+name,'results.json').read_text()) for prefix in ('release_','pair_')]
    assert len(a['cases'])==129 and a['cases']==b['cases'],name
    print('Identical serial and concurrent cases',name,len(a['cases']))
for name in ('dev1','fresh1','strong_competent_baseline','winner','decoupled_or_static'):
    a,b=[json.loads(Path('results/r3',prefix+name,'results.json').read_text()) for prefix in ('gate_','v3_')]
    assert len(a['cases'])==len(b['cases'])==129
    for old,new in zip(a['cases'],b['cases']):
        if 'value' in old:
            assert new['limit']<=old['limit']
            assert new['pass']==(new['value']<=new['limit'])
            assert (old['family'],old['name'],old['value'])==(new['family'],new['name'],new['value'])
        else:
            assert old==new
    print('Matched all measurements before tightening',name)
