from pathlib import Path
from hashlib import sha256
p = Path('tests/integration.py')
pins = {}
for name,sep in [('utils_detector',b'    def resolve('),('utils_feature',b'def review('),('frontend',None),('utils_filter',None),('pipeline',None)]:
    src=Path('environment',name+'.py').read_bytes()
    length=src.index(sep) if sep else len(src)
    pins[name]=(length,sha256(src[:length]).hexdigest(),sha256(src).hexdigest() if sep else None)
p.write_text('''"""Load only the fixed acquisition code in the scoring process."""
from pathlib import Path
import types
import sys
from hashlib import sha256

PINS = '''+repr(pins)+'''


def install():
    for name in ('utils_filter','utils_detector','utils_feature','frontend','pipeline'):
        size,digest,starter = PINS[name]
        path = Path('/workspace',name+'.py')
        data = path.read_bytes()
        if sha256(data[:size]).hexdigest()!=digest or (not starter and len(data)!=size):
            raise ValueError('Changed acquisition or runner: '+name)
        if starter and sha256(data).hexdigest()==starter:
            raise ValueError('Starter unchanged: '+name)
        if name in ('utils_detector','utils_filter','frontend'):
            mod = sys.modules[name] = types.ModuleType(name)
            exec(compile(data[:size],str(path),'exec'),mod.__dict__)
''')
