from pathlib import Path
import re,hashlib
base=Path(__file__).resolve().parents[1]
task=base.parents[1]/'tasks'/base.name
bad=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|arxiv|biorxiv|github|gitlab|yqx7150|dp[-_ ]?mdm|10\.1088|add83a|2405\.05763|detail-preserving|physics in medicine|Mengxiao|Jiahao|Xiaolin|Qiqing|Qiegen|Dong Liang|Ran Hong|Nanchang'
lines=[]
for p in sorted(task.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file():continue
    name=p.relative_to(task).as_posix()
    data=p.read_text()
    assert not re.search(bad,name+'\n'+data,re.I),name
    assert all('apache.org' in url for url in re.findall(r'https?://\S+',data)),name
    if name.startswith('environment/') or name in ['instruction.md','task.toml']:
        lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name)
assert len(lines)==11 and not (task/'README.md').exists()
p=base/'PUBLIC-HANDOFF.md'
header=p.read_text().split('```text')[0]
p.write_text(header+'```text\n'+'\n'.join(lines)+'\n```\n')
print('Verified',len(lines),'public hashes and screened',sum(p.is_file() for p in task.rglob('*')),'files')
