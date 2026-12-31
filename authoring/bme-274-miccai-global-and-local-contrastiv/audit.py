import ast
import hashlib
from pathlib import Path
import re
import tomllib

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
config = tomllib.loads((t/'task.toml').read_text())
assert config['environment']['gpus']==0 and 'environment' not in config['verifier']
assert not (t/'environment/docker-compose.yaml').exists()
bad = re.compile(r'PTACL|ecgcmr|Selivanov|Müller|Turgut|Stolt|Rückert|Rueckert|MICCAI|arxiv|biorxiv|10\.1007|doi\b|github|gitlab|uk biobank|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|Global and Local Contrastive Learning',re.I)
public=[]
for path in sorted(t.rglob('*')):
    assert not path.is_symlink()
    if path.is_dir():
        continue
    data = path.read_bytes()
    name = str(path.relative_to(t))
    assert not bad.search(name+'\n'+data.decode()), name
    if name.startswith('environment/') or name in {'task.toml','instruction.md'}:
        public.append(hashlib.sha256(data).hexdigest()+'  '+name)
    if path.suffix=='.py':
        ast.parse(data)
assert len(public)==9
source = a/'upstream-repo/ecgcmr/multimodal/multimodal_loss'
def classes(path):
    return {c.name:ast.dump(c.body[-1]) for c in ast.parse(path.read_text()).body if isinstance(c,ast.ClassDef)}
for name,tree in classes(t/'environment/objectives.py').items():
    src = source/('GlobalMultiModalLoss.py' if name.startswith('Global') else 'LocalMultiModalLossSoft.py')
    assert classes(src)[name]==tree
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256 of all public files, relative to the task root. The public tree has no symlinks, archives, data bundles or hidden suite. Public filenames and contents and the remaining task files were checked for identifying citations, names, repository references, mirrors and machine identifiers. No provenance or anonymity leaks found in file contents or relative paths. The supplied outer task ID is unchanged.

```text
'''+'\n'.join(public)+'\n```\n')
print('Checked sources, configuration, upstream loss forward ASTs and', len(public),'public hashes')
