import hashlib
import re
from pathlib import Path
import tomllib
A = Path(__file__).resolve().parent
T = A.parents[1]/'tasks'/A.name
paths = sorted(p for p in T.rglob('*') if p.is_file())
assert not any(p.is_symlink() for p in T.rglob('*'))
patterns = [
    r'(?i)spera|sees4321|neurips|Hanyang|arxiv|biorxiv|github|gitlab|doi\b|2610\.10571|8fcefeda|jepa|RSReg',
    r'(?i)Minsu|Ye-Sung|Hyeseong|Wooseok|Joshua|Chang-Hwan|\bKim\b|\bJeon\b|\bHyung\b|\bLee\b|\bIm\b',
    r'(?i)zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|https?://',
]
for p in paths:
    buf=str(p.relative_to(T))+'\n'+p.read_text()
    for pattern in patterns:
        hits=re.findall(pattern,buf)
        assert not hits, (p,hits)
assert (T/'solution/solve.sh').stat().st_mode & 0o111
assert (T/'tests/test.sh').stat().st_mode & 0o111
assert tomllib.loads((T/'task.toml').read_text())['environment']['gpus']==0
public=[p for p in paths if p.relative_to(T).parts[0] in ['environment','task.toml','instruction.md']]
manifest=['# Blind handoff', '', 'SHA-256 over the exact public bytes, relative to the task root.', '', '```']
for p in public:
    manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(T)))
manifest += ['```','', f'Checked {len(public)} public files and {len(paths)} files in the full task tree. No identifying citations, names, repository or mirror URLs, host paths, personal account names, hostnames, internal groups, linked files or archives found. The prescribed outer task ID is excluded from file contents and relative paths. One smoke fixture, CPU only. No hidden data or oracle files are copied into the image.', '', 'For human recipients, supply UPSTREAM-LICENSE.txt from this private authoring package together with any copy. It contains the required named copyright notice and noncommercial terms. Keep those materials outside the blind runtime.']
(A/'PUBLIC-HANDOFF.md').write_text('\n'.join(manifest)+'\n')
print('audited',len(paths),'files')

# Round 2 scope
with (A/"PUBLIC-HANDOFF.md").open("a") as out:
    out.write('\n## Round 2 review scope\n\nFor blind review use only the public files listed above. The packet deadline falls at the end of each 50 ms gate. A recording starts at index zero and can follow a previous recording on the same instrument. Each of the 40 decisions is final, including ensemble member order. The target geometry stays fixed as the acquisition geometry moves. The uninterrupted bank shares a subtree across routes. Only the controller state selects the distal tree, interference map and retention. Rewiring a tree and changing the controller state have distinct effects on renewal. Verify the readout rails after noise and before burst storage. Score each of six axes over all 192 recordings and separately within each population in the contract. The one dummy smoke call tests the interface only.\n')
