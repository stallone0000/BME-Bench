from pathlib import Path
import re,hashlib
here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
public=[]
for p in sorted(root.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir():continue
    assert p.suffix not in {'.zip','.gz','.tar','.pyc'}
    data=p.read_bytes()
    assert not re.search(rb'(?i)dbconformer|ieee|jbhi|wzwvv|ziwei|hongbin|tianwang|xingyi|siyang|dongrui|2506\.21140|3622725|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|dual.branch convolutional transformer',data),p
    if b'https://' in data or b'http://' in data:assert p.name=='NOTICE.md'
    if p.parent.name=='environment' or p.name in ('instruction.md','task.toml'):
        public.append(hashlib.sha256(data).hexdigest()+'  '+str(p.relative_to(root)))
assert len(public)==10
f=here/'PUBLIC-HANDOFF.md'
f.write_text(f.read_text().split('```text')[0].replace('No network access or GPU is required.', 'Harbor enforces no-network mode. CPU inference uses no GPU.')+'```text\n'+'\n'.join(public)+'\n```\n')
