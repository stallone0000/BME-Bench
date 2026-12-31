from pathlib import Path
import hashlib, re, tomllib, ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=sorted(p for p in t.rglob('*') if p.is_file())
deny=r'linym|yimeng|nan wang|daniel|polak|xiaozhi|aizada|nurdinova|cauley|setsompop|mobile[-_ ]?grappa|magnetic resonance in medicine|arxiv|biorxiv|github|gitlab|doi[.:/]|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://|mrm[.]|2511[.]06257|fc7a9ea7'
assert not any(p.is_symlink() for p in t.rglob('*'))
for p in files:
    assert not re.search(deny,str(p.relative_to(t))+' '+p.read_text(),re.I),p
    if p.suffix=='.py':ast.parse(p.read_text())
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']['gpus']==0 and meta['verifier']=={'timeout_sec':600.}
assert all((t/p).stat().st_mode&0o111 for p in ['tests/test.sh','solution/solve.sh'])
public=[p for p in files if p.parent==t or t/'environment' in p.parents]
def hashes(paths):
    return ''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in paths)
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public handoff

The following SHA-256 manifest covers every file in the public build context and both root documents. Paths are relative to the task directory. One noiseless interface check ships with the calibration modules. The contract specifies a single scan-to-calibration interface, six acquisition regimes, 96 scans and 35 score ceilings. Use the contract and scanner modules for independent verification. Check both the temporal and receiver covariance at clipped readout boundaries. Ghost error uses the exterior of the tissue mask and the norm of the entire target reconstruction. The supplied engine and worker remain fixed.

The full task tree passed a text and filename scan and manual review for paper identity, author and venue strings, publication identifiers, upstream links, personal or host identifiers, internal paths, groups and mirrors. No provenance or anonymity leaks were found. All files are plain text. There are no archives or symlinks in the task.

```text
'''+hashes(public)+'''```
''')
(a/'task.sha256').write_text(hashes(files))
print(len(public),len(files))
