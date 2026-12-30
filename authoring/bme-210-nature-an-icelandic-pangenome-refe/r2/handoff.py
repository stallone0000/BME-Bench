from pathlib import Path
import hashlib,re,runpy
a=Path(__file__).resolve().parent.parent
task=a.parent.parent/'tasks'/a.name
public=[task/'instruction.md',task/'task.toml',*sorted(i for i in (task/'environment').rglob('*') if i.is_file())]
assert len(public)==20
fixed=runpy.run_path(str(task/'tests/grade.py'))
sha=lambda b:hashlib.sha256(b).hexdigest()
for p in task.rglob('*'):
 assert not p.is_symlink()
 if p.is_file():
  assert not re.search(r'https?://|/data/|/home/|github|gitlab|biorxiv|arxiv|doi\.org|iceland|weaver|emblask|decodegenetics|nature\b|shiqilong|zhousongtang|hongyisen|spark-7873|labdata|mirror|tsinghua',p.read_text(),re.I),p
for p in (task/'environment/src').iterdir():
 b=p.read_bytes()
 if p.name in fixed['FIXED_FILES_SHA256']: assert sha(b)==fixed['FIXED_FILES_SHA256'][p.name]
 else:
  info=fixed['EDITABLE_SPECS'][p.name]
  assert sha(b)==info['starter_sha256'] and sha(b[:info['prefix_len']])==info['prefix_sha256']
c=(task/'environment/CONTRACT.md').read_text()
for key,row in fixed['LIMITS'].items():
 label=key.split('_')[-1].capitalize()
 assert '| '+label+' | '+' | '.join(f'{x:.4f}' for x in row)+' |' in c
manifest='\n'.join(f'{sha(p.read_bytes())}  {p.relative_to(task)}' for p in public)
(a/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

The C++17 mapper uses the existing two editable translation units and fixed driver. The new contract defines per-member serial capture, depletion, carryover, inventory consistency, two pulse-specific errors and four mapping or inheritance errors. Check all six limits per regime and all six pooled limits. The prior round's partition law and score table no longer apply.

The public smoke test checks a single three-fragment interface example. CPU-only ARM64 execution uses two cores. The solution, verifier and authoring materials are outside the build context. Public text and sources were checked for publication, identity, infrastructure and mirror references. The task contains no symlinks.

## Public SHA-256 manifest

Paths are relative to the task root.

```text
"""+manifest+"\n```\n")
print('20 public files, 10 fixed sources, 2 starter and prefix pairs, 42 limits verified')
