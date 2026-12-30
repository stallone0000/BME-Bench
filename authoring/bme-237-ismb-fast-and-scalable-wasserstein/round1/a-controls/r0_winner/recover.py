"""Recover the winning module from the local trajectory. Check hashes before replay."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

DIGESTS = {9: '812e2406bc32d338c97f6eafef2d56ebe9e38b0b050ced901fff695751be5798', 17: '8e27ebadd1d16b183d09dda998b0bea28141b817e3aa8e60972262e0c5d0ff6e', 33: 'c6f0387d78eb9f1dcb49b6df1a37b5d1729ebad907ad713f6d065b386aabd16c', 46: 'd385f926cd6e0da3b2a81d4db1dd48b84fb503fdb1c69915b141d191529fe388'}
steps = json.loads(Path(sys.argv[1]).read_text())['steps']
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root/'panel').mkdir()
    for i in (9,17,33,46):
        if i==46:
            snapshot = steps[45]['observation']['results'][0]['content']
            source = json.loads(snapshot.split('Output:',1)[1])['output'].split('\n.\n..\n')[0]+'\n'
            assert (root/'panel/ot.py').read_text()==source
            print('matched complete pre-final module from step 45')
        cmd = steps[i]['tool_calls'][0]['arguments']['input'].split('cmd:`')[1]
        body = cmd.split('\nPY\n')[0].split("<<'PY'\n")[1].replace('\\\\','\\')
        assert hashlib.sha256(body.encode()).hexdigest() == DIGESTS[i]
        if i==9:
            (root/'panel/ot.py').write_text(body+'\n')
        else:
            exec(body.replace("Path('panel/ot.py')","root/'panel/ot.py'"))
    assert (root/'panel/ot.py').read_bytes()==Path(__file__).with_name('panel').joinpath('ot.py').read_bytes()
    print('matched',hashlib.sha256((root/'panel/ot.py').read_bytes()).hexdigest())
