import ast,hashlib,json
from pathlib import Path
manifest={}
for filename,hook in [('reader.py','rate'),('loader.py','restore'),('scan.py',None),('calibration.bin',None)]:
 raw=Path('environment',filename).read_bytes()
 rec={}
 if hook:
    tree=ast.parse(raw)
    fn,=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==hook]
    rec.update(hook=hook,starter=hashlib.sha256(ast.dump(fn).encode()).hexdigest())
    fn.body=[ast.Pass()]
    raw=ast.dump(tree).encode()
 rec['sha']=hashlib.sha256(raw).hexdigest()
 manifest[filename]=rec
Path('tests/frozen.json').write_text(json.dumps(manifest,indent=2)+'\n')
