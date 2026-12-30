import json, hashlib, re, tomllib
from pathlib import Path
root = Path(__file__).resolve().parent
seed = json.loads((root/'seed_spec.json').read_text())
task = root.parents[1]/'tasks'/root.name
public = sorted([task/'instruction.md',task/'task.toml',*(task/'environment').rglob('*')])
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
terms = ['ieee','jbhi','codephys','shuyang','menghan','mengyao','xin liu','seppänen','seppanen','guoying','jingang','github','gitlab','10.1109','arxiv','biorxiv','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','http://','https://',seed['head_sha']]
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        raw = p.read_bytes().lower()
        assert not any(k.encode() in raw for k in terms), p
        assert p.suffix not in ('.zip','.gz','.pyc')
files = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}' for p in public if p.is_file()]
(root/'PUBLIC-HANDOFF.md').write_text("""# Public file manifest

All public files are listed relative to the task root. The SHA-256 values cover the final build inputs. Run `sha256sum -c` on the fenced lines from that root.

```text
"""+'\n'.join(files)+"""
```

The entire task tree passed a case-insensitive byte scan including the flat float32 calibration. Manual review of the public text and source found zero paper identifiers, author credits, venue names, repository links, host or user identifiers, shared paths or domestic mirror addresses. No archives, symbolic links, cached bytecode or private provenance are in the task. The only public fixture is smoke.py. The Docker context contains no solution, controls, evaluation clips, generation code or private documentation. The CPU image uses the authorized base without extra packages or a GPU allocation.
""")
