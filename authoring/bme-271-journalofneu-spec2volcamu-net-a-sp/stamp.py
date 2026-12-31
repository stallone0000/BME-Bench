from pathlib import Path
import hashlib,ast,re
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).parent.name
tree=ast.parse((t/'environment/model.py').read_text())
for x in ast.walk(tree):
    if isinstance(x,ast.FunctionDef) and x.name in ['restore','calibrate']:
        x.body=[ast.Pass()]
v=t/'tests/verify.py'
text=v.read_text()
for label,content in [('MODEL',ast.dump(tree).encode()),('INSTRUMENT',(t/'environment/instrument.py').read_bytes())]:
    text=re.sub("!= '(?:"+label+"|[0-9a-f]{64})':\n( *raise ValueError\\('"+("change" if label=="MODEL" else "instrument")+")",
                "!= '"+hashlib.sha256(content).hexdigest()+"':\n"+r"\1",text)
v.write_text(text)
