from pathlib import Path
import hashlib, json, re
from harbor.models.task.config import TaskConfig
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
cfg=TaskConfig.model_validate_toml((t/'task.toml').read_text())
assert cfg.environment.cpus==2 and cfg.environment.gpus==0 and cfg.verifier.environment is None
s=json.loads((a/'seed_spec.json').read_text())
ban=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\.org|2605\.11555|miccai|scribbledose|icherishxixixi|GDP-HMM|DoseSCP|DoseSP|SGDGM|'+s['head_sha']
authors=r'Zhenxi|Zhang|Yitao|Zhuang|Yao Pu|Peixin|Zirong|Yan Xia|Hui Li|Bin Li|Fuchen|Ge Ren'
files=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if f.is_dir(): continue
    r=f.relative_to(t)
    raw=f.read_bytes()
    content=raw.decode()
    assert not re.search(ban,content,re.I),r
    if str(r)=='tests/LICENSE':
        assert raw==(a/'upstream-repo/LICENSE').read_bytes()
    else:
        assert not re.search(r"\b(?:"+authors+r")\b",content,re.I),r
    if r.parts[0]=='environment' or len(r.parts)==1:
        files.append(hashlib.sha256(raw).hexdigest()+'  '+str(r))
assert len(files)==9
(a/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

Harbor 0.28.0 parsed the CPU task configuration. The public surface consists of the nine files below. Their contents passed the source identity, paper citation, personal identifier, host, shared path and mirror scan and manual inspection. No archives or symlinks are present in the task. The private verifier carries the copyright notice verbatim. It stays outside the workspace image. Keep that notice with any redistribution.

SHA-256, paths relative to task root

```text
"""+'\n'.join(files)+'\n```\n')
