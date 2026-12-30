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
for f in ['blocks.py','calibration.bin']:
 assert (task/'environment'/f).read_bytes()==(task/'tests'/f).read_bytes()
for f in ['alignment.py','decoder.py']:
 assert Path('a-controls/r4/strong_competent_baseline',f).read_bytes()==Path('b-controls/r3/weighted',f).read_bytes()
print('Frozen graph, calibration and weighted control match')
