from pathlib import Path
import hashlib,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
paths=[t/'instruction.md',t/'task.toml',*sorted(x for x in (t/'environment').rglob('*') if x.is_file())]
assert len(paths)==11
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(r'github|\bdoi\b|arxiv|stim1|aimmd|/data/|/home/|shiqilong|spark-|mirror|biorxiv|PNAS|horvath|hummer',p.read_text(),re.I), p
text="""# Public handoff for Round 1

The public surface consists of the eleven plain-text files listed below. The two extension markers, frozen integration path and single dummy interface check are preserved. The contract defines released targets, two acquisition protocols, per-site restart limits, scoring and runtime requirements. Every regime is scored independently. The public workspace contains no hidden fixtures or scoring code.

Checked for source identifiers, authors, publication metadata, personal and infrastructure paths, hostnames, repository and mirror references. Standard license text and legal notices remain. The externally assigned directory identifier is absent from the public content.

SHA-256 digests relative to task root

```text
"""
for p in paths:
    text+=hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n'
(a/'PUBLIC-HANDOFF.md').write_text(text+'```\n')
