"""Compare the installed helper with the pinned NumPy branch in isolation."""
import ast
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, '/workspace')
import utils_feature
from verify_integration import check_editable_prefixes_and_signatures

source = ast.parse(Path('/upstream.py').read_text())
node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_spectrum')
scope = dict(np=np, math=math, torch=None)
exec(compile(ast.Module([node], []), '/upstream.py', 'exec'), scope)
for size, bins in [(512, 512), (511, 32), (513, 64)]:
    x = np.sin(2*np.pi*180*np.arange(size)/2000)
    x.flags.writeable = False
    kwargs = {} if bins == 512 else dict(ps_FreqSeg=bins, ps_MinFreqHz=80, ps_MaxFreqHz=500)
    out = utils_feature.compute_spectrum(x, **kwargs)
    assert out.shape == (bins, size) and out.dtype == np.float64
    assert np.isfinite(out).all() and out.max() > 0
    np.testing.assert_array_equal(out, scope['compute_spectrum'](x, **kwargs))
    print(out.shape, 'identical to upstream')
ok, detail = check_editable_prefixes_and_signatures()
print(ok, detail)
if sys.argv[1] == 'starter':
    assert not ok and 'utils_feature.py is identical to starter' in detail
else:
    assert ok
    p = Path('utils_feature.py')
    p.write_bytes(p.read_bytes().replace(b'import math', b'import cmath', 1))
    ok, detail = check_editable_prefixes_and_signatures()
    print(ok, detail)
    assert not ok and 'utils_feature.py prefix' in detail
