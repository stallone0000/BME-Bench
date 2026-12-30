from pathlib import Path
from hashlib import sha256
import re,sys,tomllib,json,ast,struct

here=Path(__file__).resolve().parent
task=here.parents[1]/'tasks'/here.name
seed=json.loads((here/'seed_spec.json').read_text())
terms=[seed[k] for k in ['title','venue','paper_url','repo_url','head_sha']]
terms+=['zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','github','gitlab','arxiv','biorxiv','doi:','2602.22555','sicheng','hongwang','shan yu','qiwei','avde','ddicee','labram','Tian et al','Dai et al','http://','https://']
pub={}
scanned=0
for f in sorted(task.rglob('*')):
    assert not f.is_symlink(), f
    if f.is_dir(): continue
    scanned+=1
    data=f.read_bytes()
    rel=f.relative_to(task).as_posix()
    folded=(rel.encode()+b'\n'+data).lower()
    for term in terms:
        assert term.lower().encode() not in folded,(f,term)
    assert f.suffix not in ['.pyc','.zip','.gz','.tar','.pth','.pt']
    if f.suffix=='.npy':
        assert data.startswith(b'\x93NUMPY\x01\x00')
        size=struct.unpack('<H',data[8:10])[0]
        header=ast.literal_eval(data[10:10+size].decode())
        assert header=={'descr':'<f4','fortran_order':False,'shape':(76049,)}
        assert len(data)==10+size+4*76049
    else:
        data.decode()
        if f.suffix=='.py':
            src=data.decode()
            if f.name=='render.py': src='class Extension:\n'+src
            ast.parse(src)
    if rel.startswith('environment/') or rel in ['instruction.md','task.toml']:
        pub[rel]=sha256(data).hexdigest()
spec=tomllib.loads((task/'task.toml').read_text())
assert spec['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
assert spec['verifier']=={'timeout_sec':600.0}
assert not (task/'environment/docker-compose.yaml').exists()
assert (task/'solution/solve.sh').stat().st_mode & 0o111
assert (task/'tests/test.sh').stat().st_mode & 0o111
out=['# Public handoff for Round 2','',f'{len(pub)} public files. Paths are relative to the task root. SHA-256 covers the delivered bytes, including the raw numeric calibration.','',
     f'Inspected all {scanned} task files and relative paths, including solution, verifier and binary payload. Zero provenance or anonymity leaks found. The weight file has only a NumPy header and 76,049 float32 parameters. No archives, symlinks or external dependencies are bundled. One public interface smoke. CPU only.','',
     'The initial four-run release precedes acquisition of the final two EEG and optical recordings. The six-run release supplies the four-scale instrument. The contract defines the two sensor channels, phase convention, allowed event support, forecast consistency, all six risks and the pooled and per-regime limits. The private source mapping, controls and run logs stay outside the task.','', '~~~text']
out.extend(f'{digest}  {rel}' for rel,digest in pub.items())
out.append('~~~')
(here/'PUBLIC-HANDOFF.md').write_text('\n'.join(out)+'\n')
print('clean:',scanned,'files /',len(pub),'public')
