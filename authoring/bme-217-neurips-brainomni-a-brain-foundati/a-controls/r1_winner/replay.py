from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import os
here=Path(__file__).resolve().parent
with TemporaryDirectory() as tempat:
    root=Path(tempat)
    for n in ['spatial','codec']:
        (root/(n+'.py')).write_bytes((here/'../../r2/previous/environment'/(n+'.py')).read_bytes())
    with (here/'edits.sh').open('w') as out:
        for i in (3,6,12,15,18):
            s=(here/f'{i}.txt').read_text().replace(r'\\n',r'\n')
            script=s.split('python3 smoke.py')[0].split('OPENBLAS_NUM_THREADS')[0]
            out.write(script)
    subprocess.run(['bash','-e'],input=(here/'edits.sh').read_text().replace('/tmp/',tempat+'/'),text=True,cwd=root,check=True)
    for n in ['spatial','codec']:
        (here/(n+'.inc')).write_bytes((root/(n+'.py')).read_bytes().split(b'    # BEGIN EDIT\n')[1].split(b'    # END EDIT')[0])
