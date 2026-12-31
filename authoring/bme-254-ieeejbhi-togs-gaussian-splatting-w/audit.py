from pathlib import Path
import hashlib,json,re,tomllib
a=Path(__file__).resolve().parent
root=a.parents[1]/'tasks'/a.name
files=sorted(p for p in root.rglob('*') if p.is_file())
pattern=r'togs|ieee|jbhi|arxiv|biorxiv|10\.1109|3575613|2403\.19586|hustvl|github|gitlab|Shuai Zhang|Huangxuan Zhao|Zhenghong Zhou|Guanjun Wu|Chuansheng Zheng|Xinggang Wang|Wenyu Liu|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|7eae4d54|temporal opacity offset'
public=[]
for p in files:
    s=p.read_text()
    rel=str(p.relative_to(root))
    assert not p.is_symlink() and not re.search(pattern,s+rel,re.I),rel
    if p.suffix=='.py': compile(s,rel,'exec')
    if rel=='task.toml': assert tomllib.loads(s)['environment']['gpus']==0
    if rel.startswith('environment/') or rel in ['instruction.md','task.toml']:
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+rel)
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 2

The contract describes a 192-study CPU reconstruction suite with six errors, four local ceilings and a separate pooled ceiling for each error. The projection API returns nominal geometry. Acquisition includes residual roll and magnification, then a two-bank detector with opposite readout directions and independent response changes. The required result remains (P, R, D). Every successful submission must complete the full suite. The contract gives the nonnegative error bound for early rejection.

SHA-256 from the task root. The complete task tree passed a text, filename and symlink audit for paper identity, venue, authors, repository links, commit identifiers, local infrastructure, accounts and mirrors. The public surface contains no target provenance or host identity. The original third-party research license and required Inria attribution remain. No archives or binary payloads. The development image uses CPU only. Only the blank smoke fixture is public.

```text
'''+'\n'.join(public)+'\n```\n')
print(len(files),'files inspected,',len(public),'public')
