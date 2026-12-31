from pathlib import Path
import hashlib,json,re,tomllib,ast
from harbor.models.task.task import Task

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
task=Task(t)
assert task.config.verifier.timeout_sec==600 and not task.config.environment.gpus
assert not task.config.verifier.environment
assert (t/'solution/solve.sh').stat().st_mode&0o111
assert (t/'tests/test.sh').stat().st_mode&0o111
terms=r'(?i)mosaic|precentral|doi\b|arxiv|biorxiv|github|gitlab|nature|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|zhousongtang|shiqilong|hongyisen|stallone|https?://|\b(Deo|Okorokova|Pritchard|Hahn|Card|Nason|Jude|Hosman|Choi|Qiu|Meng|Wairagkar|Nicolas|Kamdar|Iacobacci|Acosta|Hochberg|Cash|Williams|Rubin|Brandman|Stavisky|AuYong|Pandarinath|Downey|Bensmaia|Henderson|Willett)\b'
public=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if f.is_dir(): continue
    src=f.read_text()
    assert not re.search(terms,src),(f,re.search(terms,src))
    if f.suffix=='.py': ast.parse(src)
    name=str(f.relative_to(t))
    if name.startswith('environment/') or name in ['task.toml','instruction.md']:
        public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+name)
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/Code/Utils/dPCA/dPCA-master/License.md').read_bytes()
checks=(t/'tests/check.py').read_text()
limits=[ast.literal_eval(re.search(k+r' = np.array\((.*)\)',checks)[1]) for k in ('LIMIT','WORST')]
contract=(t/'environment/CONTRACT.md').read_text()
assert list(zip(*limits))==[tuple(map(float,line.split('|')[2:4])) for line in contract.splitlines()[-6:]]
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The paths below are relative to the task root. SHA-256 covers the complete build context, instruction and task configuration. The image has one synthetic interface check. The reference, controls, generator, hidden inputs, scorer and research record are outside the build context.

All task files are text. Review and a recursive content scan found zero paper or author identifiers, source links, private usernames, host paths, host identifiers or mirror URLs. The supplied task directory ID is external to those files. The bundled sublibrary retains its separate MIT notice verbatim. Harbor parsed the configuration. The published thresholds match the grader.

```text
'''+ '\n'.join(public)+'\n```\n')
print('\n'.join(public))
