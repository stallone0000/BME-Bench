"""Load only the fixed acquisition code in the scoring process."""
from pathlib import Path
import types
import sys
from hashlib import sha256

PINS = {'utils_detector': (7482, 'ab31a19baaf146a5bef2933564cef902630088c2deded1fb56e4c3415d6d9629', 'c1d98b186178c0e86e22ca66b8d34be0bf75651cc71d1f145715fb85128ac36e'), 'utils_feature': (1671, '3c4cef47dd547d8d1d307ad721e0b5b0990f2fe2326ecfddda22cebc1378340c', '266ec7422cf6917eee69bd8b853b81f12ccf15d28b0c04bc8774bf1524867790'), 'frontend': (1229, 'c16a7e3db377d93960dd681146c6afcaa659874c2612d5b208e6ec3ac3f08f18', None), 'utils_filter': (1115, 'ced3aed28f2b4da90ea7d5ac51705dc6819759a8dca2739f8a31536373a8cb57', None), 'pipeline': (381, '4a49fb4eb350497b6a3cbcbe08dfadc400aeeaa9b948eb5297380dadb8e7dea5', None)}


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
