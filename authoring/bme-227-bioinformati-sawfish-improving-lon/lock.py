import hashlib,pathlib
files=['main.cpp','family.hpp','build.sh','src/graph.cpp','src/alignment_engine.cpp','src/sisd_alignment_engine.cpp','src/sisd_alignment_engine.hpp','spoa/graph.hpp','spoa/alignment_engine.hpp']
with open('tests/check.py','w') as out:
    print('from hashlib import sha256\nfrom pathlib import Path\nfixed={',file=out)
    for name in files:
        b=pathlib.Path('environment',name).read_bytes()
        if name=='src/graph.cpp': b=b.split(b'// BEGIN EXTENSION\n')[0]
        print(f"    '{name}':'{hashlib.sha256(b).hexdigest()}',",file=out)
    print("""}
for name,digest in fixed.items():
    data=Path(name).read_bytes()
    if name=='src/graph.cpp':
        data,marker,tail=data.partition(b'// BEGIN EXTENSION\\n')
        assert marker
    assert sha256(data).hexdigest()==digest, name
""",file=out)
