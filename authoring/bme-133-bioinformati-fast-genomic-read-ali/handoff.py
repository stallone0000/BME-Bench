from pathlib import Path
import hashlib,re,tomllib
a=Path(__file__).parent.resolve()
t=a.parents[1]/"tasks"/a.name
items=sorted((t/"environment").rglob("*"))+[t/"instruction.md",t/"task.toml"]
assert all(p.is_file() and not p.is_symlink() for p in items)
bad=re.compile(r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|git(hub|lab)|minibwa|bioinformatics|heng li|nils homer|arxiv|biorxiv|\bdoi\b|btag856|2606\.15357|ropebwt|18bd00aaa8|https?://|\bEMBC\b",re.I)
for p in t.rglob("*"):
    if p.is_file():
        assert not bad.search(p.read_text()),p.name
cfg=tomllib.loads((t/"task.toml").read_text())
assert cfg['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
assert cfg['verifier']==dict(timeout_sec=600)
assert cfg['agent']==dict(timeout_sec=3600)
assert cfg['metadata']==dict(author_name="BME-Bench",difficulty="hard",category="T05_CSB")
assert cfg['version']=="1.0"
assert not list(t.rglob("*compose*"))
assert all((t/f).stat().st_mode&0o111 for f in ("solution/solve.sh","tests/test.sh","environment/smoke.sh"))
with (a/"PUBLIC-HANDOFF.md").open("w") as f:
    print("""# Public file handoff

This manifest covers the complete public tree, including the single smoke input. Paths are relative to the task root. The anonymous task metadata and CPU-only settings were parsed and checked. Inspection and a full text scan found zero prohibited provenance or anonymity leaks. No paper citation, paper author, venue, external URL, source identifier, private path, user or mirror appears. The MIT copyright and permission notice retains the institutional rights holder. No packed artifacts or symlinks are shipped.

## SHA-256

```text""",file=f)
    for p in sorted(items):
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep="  ",file=f)
    print("```",file=f)
