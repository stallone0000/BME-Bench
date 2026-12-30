from pathlib import Path
import re,hashlib
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
public=sorted(p for p in t.rglob('*') if p.is_file() and p.relative_to(t).parts[0] not in ['tests','solution'])
assert len(public)==9
for p in t.rglob('*'):
 assert not p.is_symlink()
 if p.is_file():
  assert not re.search(r'github|gitlab|arxiv|biorxiv|doi.org|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|ln.tracker|ieee|from slices? to sequence|3701886|2503\.07933|Qinji|Dakai|Yirui|Dazhou|Zhanghexuan|Yanzhou|Yun Bian|Xiaowei|Kuaile|Na Shen|Xianghua|Dandan Zheng|Dashan Ai|Yi Guo|Ke Yan|Le Lu',p.read_text(),re.I),p
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256 digests use paths relative to the task root. The full task tree passed the identifier and path audit. The nine public files contain no paper or repository provenance, personal accounts, host identifiers, internal paths or mirror URLs. Corporate copyright and license notices remain. The only public fixture checks the interface on two blank planes.

```text
'''+''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n' for p in public)+'```\n')
