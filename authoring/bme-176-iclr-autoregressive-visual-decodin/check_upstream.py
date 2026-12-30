"""Compare a fresh extraction in scratch space to the frozen starter."""
from pathlib import Path
import subprocess
import tempfile

root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
archive=root.parents[1]/'easy-pool'/(root.name+'__round-0')
sha=subprocess.check_output(['git','-C',str(root/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()
assert sha=='3be06a90ae69932c203bf4ae45d90803d8e752ed'
with tempfile.TemporaryDirectory() as dst:
    scratch=Path(dst)
    vendor=(root/'vendor.py').read_text()
    orig="out=a.parents[1]/'tasks'/a.name/'environment/models'"
    assert vendor.count(orig)==1
    vendor=vendor.replace(orig,'out=scratch')
    exec(compile(vendor,'vendor.py','exec'),{'__file__':str(root/'vendor.py'),'scratch':scratch})
    assert sorted(f.name for f in scratch.iterdir())==sorted(f.name for f in (task/'environment/models').iterdir())
    for f in scratch.iterdir():
        live=task/'environment/models'/f.name
        assert f.read_bytes()==live.read_bytes()==(archive/'environment/models'/f.name).read_bytes()
for n in ('calibration.py','instrument.npy','Dockerfile'):
    assert (task/'environment'/n).read_bytes()==(archive/'environment'/n).read_bytes()
print('Clean source extraction and all frozen files match the archived starter.')
