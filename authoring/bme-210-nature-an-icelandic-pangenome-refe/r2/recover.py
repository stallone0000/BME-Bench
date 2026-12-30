"""Reproduce and verify the archived two-file submission from the recorded source edits."""
from pathlib import Path
import subprocess,sys,tempfile
base=Path(__file__).resolve().parent
a=base.parent
src=a.parent.parent/'easy-pool'/(a.name+'__round-1')/'environment/src'
winner=a/'a-controls/r1_winner'
with tempfile.TemporaryDirectory() as d:
    stage=Path(d)/'src'
    stage.mkdir()
    for p in sorted(winner.glob('*.cpp')):
        key='#include "kernel.hpp"\n'
        prefix,hit,_=(src/p.name).read_text().partition(key)
        assert hit
        (stage/p.name).write_text(prefix+key+(base/(p.name+'.append')).read_text())
    for i in range(3):
        subprocess.run([sys.executable,str(base/'edits'/f'edit{i}.py')],cwd=d,check=True)
    for p in stage.iterdir():
        assert p.read_bytes()==(winner/p.name).read_bytes()
        print(p.name,p.stat().st_size)
