import hashlib,os,re
from pathlib import Path
root=Path(os.environ['t'])
public=[]
for file in sorted(root.rglob('*')):
    assert not file.is_symlink()
    if file.is_dir(): continue
    rel=file.relative_to(root)
    text=file.read_text()
    assert not re.search(r'myogestic|science advances|sciadv|2408\.07817|ads9150|nsquaredlab|Sîmpetru|Braun|Cnejevici|Höglinger|Del Vecchio|Ponfick|Prahm|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github\.com|gitlab\.com|arxiv|biorxiv|doi[.:/]|10\.1126',text,re.I),rel
    if rel.parts[0]=='environment' or len(rel.parts)==1:
        public.append(f'{hashlib.sha256(file.read_bytes()).hexdigest()}  {rel}')
assert len(public)==14
doc=Path('../PUBLIC-HANDOFF.md')
doc.write_text(doc.read_text().split('```text')[0]+'\n'.join(['```text',*public,'```','']))
print('Checked',len(public),'public files and scanned the entire task tree.')
