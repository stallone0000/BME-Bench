from pathlib import Path
import hashlib, json, re, tomllib, os, subprocess
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
seed=json.loads((root/'seed_spec.json').read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert all((root/p).is_symlink() and (root/p).exists() for p in ['paper.pdf','paper.txt','upstream-repo'])
assert subprocess.check_output(['git','-C',str(root/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
block = r'fusion.?e2pulse|e2pulse|fengqianiqan|arxiv|biorxiv|2606\.15597|miccai|github|gitlab|doi\.org|10\.5281|EMPD|Qian Feng|Hao Guo|Yan Niu|Zhenhuan Xu|Yidi Li|Taiyuan|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|'+seed['head_sha']
public = []
for file in sorted(task.rglob('*')):
    assert not file.is_symlink()
    if file.is_dir():
        continue
    raw = file.read_bytes()
    rel = str(file.relative_to(task))
    assert not re.search(block.encode(),rel.encode()+b'\n'+raw,re.I), rel
    assert file.suffix not in ['.pyc','.zip','.gz','.tar','.npz']
    if file.suffix=='.py':
        compile(raw,rel,'exec')
    elif file.suffix=='.sh':
        assert os.access(file,os.X_OK)
        subprocess.run(['bash','-n',file],check=True)
    if rel.startswith('environment/') or rel in ('task.toml','instruction.md'):
        public.append((rel,sha(file)))
spec=tomllib.loads((task/'task.toml').read_text())
assert spec['environment']['gpus']==0 and 'environment' not in spec['verifier']
assert not (task/'environment/docker-compose.yaml').exists()
assert (task/'environment/train_utils/model_handler.py').read_text().startswith((root/'model_handler.py').read_text())
assert (task/'environment/weights.bin').stat().st_size == 415744
handoff = '''# Public surface freeze

The anonymous release has one interface smoke test and one frozen binary parameter array. It requires CPU only. The image build context is environment/. No private paper links, training scripts, hidden examples, controls or solution files enter that context.

Reviewed the public text and checked the complete task tree including raw binary bytes and relative filenames with audit.py. No paper identifiers, names, citation links, venue, source URL, commit, user or host identifiers, shared paths, group or mirror strings were found. There are no symlinks, caches or archives in the task. The parameter file contains only contiguous tensor values, without metadata. The prefetch links and crosswalk stay private.

## SHA-256 relative to the task root

| File | Digest |
| --- | --- |
'''
for rel,h in public:
    handoff += f'| `{rel}` | `{h}` |\n'
(root/'PUBLIC-HANDOFF.md').write_text(handoff)
print('pass',len(public),'public files')
