from pathlib import Path
import hashlib
task=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
base=task/'environment'
names=['instrument.npy','calibration.py']+sorted(str(x.relative_to(base)) for x in (base/'models').glob('*.py'))
hashes={}
for name in names:
    data=(base/name).read_bytes()
    if name.endswith('var_eeg.py'):
        data=data.split(b'    def render(')[0]
        hashes['prefix']=len(data)
    hashes[name]=hashlib.sha256(data).hexdigest()
(task/'tests/seal.py').write_text('HASHES = '+repr(hashes)+'\n')
