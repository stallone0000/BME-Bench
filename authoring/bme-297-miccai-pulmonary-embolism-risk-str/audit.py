from pathlib import Path
from hashlib import sha256
import re, json
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
pattern = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|doi\.org|arxiv|biorxiv|miccai|genesis|creatis|persevere|10\.1007|2606\.25956|painchaud|hab[eé]mont|ligneris|serva\b|croisille|bertoletti|lampert|lutzeyer|merveille|vascular graphs are not', re.I)
public = sorted([t/'task.toml',t/'instruction.md',*(t/'environment').rglob('*')])
for x in public:
    assert not x.is_symlink()
    if x.is_file():
        assert not pattern.search(x.relative_to(t).as_posix())
        assert not pattern.search(x.read_text()), x
lines=['# Public handoff · Round 1','', 'The paired angiography contract covers both extension points, the scanner coordinates, scoring and all acceptance limits. Run python3 smoke.py for a shape check. SHA-256 digests below are relative to the task directory. The environment is CPU only. No compose override or extra packages. All public files reviewed for attribution, paper identifiers, host, personal, path and mirror leaks. No matches. Anonymous Apache terms included. No archives or symlinks. The solution, verifier, calibration logs and source record are outside the agent workspace.', '', '```']
for x in public:
    if x.is_file():
        lines.append(sha256(x.read_bytes()).hexdigest()+'  '+str(x.relative_to(t)))
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join([*lines,'```','']))
