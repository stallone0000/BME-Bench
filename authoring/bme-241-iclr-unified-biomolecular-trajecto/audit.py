from pathlib import Path
import hashlib,re,ast,tomllib
a=Path(__file__).resolve().parent
root=a.parents[1]/'tasks'/a.name
public=[root/'instruction.md',root/'task.toml',*sorted((root/'environment').rglob('*'))]
bad=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua|hf-mirror|aliyun|yaledeus|github|gitlab|arxiv|biorxiv|doi\b|iclr|Ziyang|Wenbing|Yang Liu|PVB\b|pretrained variational|unified biomolecular|2602\.07588|https?://|c08e5e3cd49'
for p in root.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file():continue
    s=p.read_text()
    assert not re.search(bad,s,re.I),p
    if p.name=='method.py':s=(root/'environment/interpolant_matcher.py').read_text().split('    def recover')[0]+s
    if p.suffix=='.py':ast.parse(s)
conf=tomllib.loads((root/'task.toml').read_text())
assert conf['environment']['gpus']==0 and 'environment' not in conf['verifier']
assert (root/'environment/interpolant_matcher.py').read_text().split('    def recover')[0]==(a/'upstream-repo/module/interpolant_matcher.py').read_text().split('INTERP_MATCHER =')[0]
assert (root/'environment/geometry.py').read_text().split('\n\n',1)[1] in (a/'upstream-repo/utils/geometry.py').read_text()
manifest='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root)) for p in public if p.is_file())
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public snapshot

The task requires joint recovery of cooperative motion and dual-channel calibration through the existing decoder interface. The agent receives the instruction and the workspace built from environment. The task metadata selects two CPUs and no GPU. The sole smoke test exercises the decoder interface. The published files contain no source attribution, study identifiers, private paths, usernames, mirror addresses, seeds, test regimes or reference implementation. A scan of every task file, including the nonpublic solution and tests, found zero provenance or anonymity matches. All task files are text. There are no symlinks or archives in the task tree.

SHA-256 from the task root

```text
'''+manifest+'\n```\n')
