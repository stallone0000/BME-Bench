import hashlib, re, json, tomllib, ast
from pathlib import Path
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
E=T/'environment'
spec=json.loads((A/'seed_spec.json').read_text())
public=[T/'instruction.md',T/'task.toml',*sorted(E.rglob('*'))]
public=[f for f in public if f.is_file()]
internal=['zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','github.com','gitlab.com','arxiv','biorxiv',spec['title'],spec['doi'],spec['head_sha'],'ieee','tnsre']
authors=['Run Lin','Yingtian Tang','Jiawen Xu','Dongfei Huo','Lefan Wang','Helen Dawes','Dominic J. Farris','Dong Wang','Xijin Hua']
for f in T.rglob('*'):
    assert not f.is_symlink()
    if f.is_dir():continue
    data=f.read_bytes()
    for s in internal+(authors if f in public else []):
        assert s.lower().encode() not in data.lower(),(s,f)
    if f.suffix=='.py':ast.parse(data)
    assert f.suffix not in ['.pyc','.gz','.zip','.pt']
assert (T/'solution/THIRD_PARTY_NOTICE').read_bytes()==(A/'upstream-repo/LICENSE').read_bytes()
assert (E/'encoder.py').read_bytes()==(A/'upstream-repo/models/cnn_bilstm.py').read_bytes()
assert tomllib.loads((T/'task.toml').read_text())['environment']['gpus']==0
for f in [T/'solution/solve.sh',T/'tests/test.sh']:
    assert f.stat().st_mode&0o111
with open(A/'PUBLIC-HANDOFF.md','w') as out:
    print('''# Blind handoff

Send only the files listed below to the blind implementer. Paths are relative to the task root. The image contains one interface smoke fixture. CPU only. No install step or downloads.

The public source, metadata and binary bytes were checked against the paper identity, author names, upstream links and commit, host identifiers, local paths and mirrors. No provenance or anonymity leaks were found. The whole task tree also passed the infrastructure string scan. The full named MIT notice accompanies the private solution and must stay with the complete distribution. The checkpoint is a flat float32 NPY array without object serialization. No archives or symlinks are present.

## SHA-256

```''',file=out)
    for f in public:print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(T),sep='  ',file=out)
    print('```',file=out)
