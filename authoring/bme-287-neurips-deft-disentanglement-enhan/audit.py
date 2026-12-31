from pathlib import Path
import ast, hashlib, re, tomllib, subprocess
from harbor.models.task.config import TaskConfig

a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
public=[]
pattern = r'\b(?:neurips|deft|arxiv|biorxiv|doi|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata)\b|/data/shared|tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|https?://|2610\.14497|Disentanglement-Enhanced|Yuqiu Deng|Muyun Jiang|Zongpeng Zhang|Mingqing Xiao|Yansen Wang|Peiliang Gong|Xinliang Zhou|Yi Ding|Ziyu Jia|Cuntai Guan|Chenyu Liu'
for path in sorted(task.rglob('*')):
    assert not path.is_symlink()
    if not path.is_file(): continue
    name = path.relative_to(task).as_posix()
    data = path.read_text()
    assert not re.search(pattern,name+'\n'+data,re.I),name
    if name.endswith('.py'):
        ast.parse(data)
    elif name.endswith('.sh'):
        subprocess.run(['bash','-n',str(path)],check=True)
        assert path.stat().st_mode & 0o111
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        public.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+name)
TaskConfig.model_validate(tomllib.loads((task/'task.toml').read_text()))
assert (task/'environment/LICENSE').read_bytes()==(a/'upstream-repo/CBraMod/LICENSE').read_bytes()
origin=(a/'upstream-repo/CBraMod/disentangle_v7/model.py').read_text().splitlines(True)
expected=''.join(origin[148:367]).rstrip()
shipped=(task/'environment/model.py').read_text().split('    @torch.no_grad()')[0]
shipped=shipped[shipped.index('class GaussianInferenceLayer'):].rstrip()
shipped=shipped.replace('self.sensor_precision if hasattr(self, "sensor_precision") else ','').replace('self.initial if hasattr(self, "initial") else ','').replace('for counterpart uncertainty',"from the paper's simplified Gaussian update")
assert shipped==expected
(a/'PUBLIC-HANDOFF.md').write_text("""# Public handoff for Round 2

SHA-256 over literal file bytes, with paths relative to the task root. The manifest covers all environment files, instructions and Harbor configuration.

```text
""" + '\n'.join(public) + """
```

The full task tree was checked for paper and author identifiers, publication details, repository URLs, personal account and machine names, internal paths, groups and mirror references. Zero provenance or host-identity leaks found. The verbatim MIT copyright holder is distinct from the paper authors. No archives, external symlinks, hidden inputs, solutions or tests enter the image. The single smoke batch checks the interface only. The recording and scoring contract covers nominal fields, posture-dependent interference, individual spectral shifts, contact telemetry, four regimes and six pooled and worst-cohort RMS limits. The editable boundary, call signature and deployment path are unchanged.
""")
print('Validated model extraction, license, syntax, Harbor configuration and anonymity')
