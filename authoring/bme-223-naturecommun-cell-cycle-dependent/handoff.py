from pathlib import Path
import hashlib, re, tomllib
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
private=re.compile(r'Bingxin|\bLu\b|Winnall|William Cross|Barnes|ucl-cssb|cin_sv|10\.1038|10\.1101|s41467|cell-cycle dependent DNA|Nature Commun|arxiv|biorxiv|github|gitlab|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun',re.I)
public=[]
for path in sorted(task.rglob('*')):
    assert not path.is_symlink()
    if not path.is_file(): continue
    name=str(path.relative_to(task))
    raw=path.read_bytes()
    assert not private.search(name+'\n'+raw.decode()), name
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        public.append(f'{hashlib.sha256(raw).hexdigest()}  {name}')
assert len(public)==10
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
for item in ['main.cpp','path.hpp']:
    h=hashlib.sha256((task/'environment'/item).read_bytes()).hexdigest()
    assert (task/'tests'/('clean_'+item)).read_bytes()==(task/'environment'/item).read_bytes()
(root/'PUBLIC-HANDOFF.md').write_text("""# Round 2 repair handoff

The task uses the C++17 driver and graph header in the workspace. Only genome.cpp is submitted. The three-division model, fold rupture and healing rules, exact pooled marker counts, shared sample order, conservation tolerance, and all 55 loss ceilings are specified in environment/CONTRACT.md. The 10 boundary calls and all ten scored panels (144,000 calls total) require valid rows and conservation. The relay panel also requires a byte-identical repeat. All public assets are listed below, relative to the task root. Verify the SHA-256 manifest from that root. The scan of filenames and text found zero paper, author, venue, repository URL, personal account, host, shared path or mirror identifiers. All task files are plain text. There are no archives or symlinks in the task. The workspace contains one shape-only example. Private references, full attribution and controls stay in the authoring package.

```text
"""+'\n'.join(public)+'\n```\n')
