from pathlib import Path
import hashlib,json
t = Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
def digest(b):
    return hashlib.sha256(b).hexdigest()
hashes={}
for name in ['model.py','extractors.py','heads.py','residual.py','pipeline.py','calibration.bin']:
    x=(t/'environment'/name).read_bytes()
    h=digest(x)
    if b'        # BEGIN EDIT\n' in x:
        a,b=x.split(b'        # BEGIN EDIT\n')
        _,c=b.split(b'        # END EDIT')
        x=a+b'        pass\n'+c
    hashes[name]=(digest(x),h)
(t/'tests'/'sealed.json').write_text(json.dumps(hashes,indent=2)+'\n')
