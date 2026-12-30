from pathlib import Path
import hashlib,json,re,tomllib
here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
pub=[root/'instruction.md',root/'task.toml']+sorted(f for f in (root/'environment').rglob('*') if f.is_file())
deny=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1038|iceland|GBA1|Weaver|Emblask|DecodeGenetics|\bNature\b|Holley|Eggertsson|Kristmundsdottir|Beyter|Skuladottir|Moore|Olason|Gylfason|Magnusson|Oddsson|Stefansson|Helgason|Masson|Sulem|Gudbjartsson|Halldorsson'
for p in root.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(deny,str(p.relative_to(root))+'\n'+p.read_text(),re.I),p
config=tomllib.loads((root/'task.toml').read_text())
assert config['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
import ast
verify=ast.parse((root/'tests/verify.py').read_text())
data={n.targets[0].id:ast.literal_eval(n.value) for n in verify.body if isinstance(n,ast.Assign) and n.targets[0].id in ('FIXED_SHA256','EDITABLE_SPECS','CEILINGS')}
for name,digest in data['FIXED_SHA256'].items():
 assert hashlib.sha256((root/'environment/src'/name).read_bytes()).hexdigest()==digest
for name,spec in data['EDITABLE_SPECS'].items():
 b=(root/'environment/src'/name).read_bytes()
 assert hashlib.sha256(b).hexdigest()==spec['starter_sha256']
 assert hashlib.sha256(b[:spec['prefix_len']]).hexdigest()==spec['prefix_sha256']
rows=[list(map(float,row.split('|')[2:-1])) for row in (root/'environment/CONTRACT.md').read_text().splitlines() if re.match(r'^\| ([0-5]|Pooled) \|',row)]
assert rows==data['CEILINGS'] and len(rows)==7 and all(len(r)==6 for r in rows)
for fn in ('solution/solve.sh','tests/test.sh'):
 assert (root/fn).stat().st_mode & 0o111
assert len(pub)==20,len(pub)
with (here/'PUBLIC-HANDOFF.md').open('w') as out:
 print('''# Round 1 public handoff

The fixed C++ driver supplies partition calibrations, mate windows and family evidence. The public contract defines the capture model, locked-link invariant and six error measures, each with six local ceilings and one pooled ceiling. Review the current contract and source manifest for this round. Older verification reports cover a different input format.

CPU-only ARM64 build. The only example is a three-fragment interface check. The task text, metadata, build context and embedded source have been reviewed for publication identifiers, personal names, infrastructure labels, local paths and mirror references. No provenance or anonymity leaks were found. There are no packed assets or symlinks in the task. The solution and verifier are outside the build context.

## SHA-256 manifest

Paths are relative to the task root.

```text''',file=out)
 for p in pub:
  print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(root),sep='  ',file=out)
 print('```',file=out)
