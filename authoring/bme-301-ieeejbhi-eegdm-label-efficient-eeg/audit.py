from pathlib import Path
import re,hashlib,tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/"tasks"/a.name
e=t/"environment"
ban=r'EEGDM|label.efficient EEG|SSMDP|LFM-CL|003b5a2|Puah|\bGoh\b|Zhang|Zixuan|Khuen|Seang|Fong|Woon|Guan|IEEE|JBHI|arxiv|biorxiv|doi\b|2508\.14086|3737616|github|gitlab|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua|hf-mirror|aliyun'
public=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink(),p
    if p.is_dir(): continue
    s=p.read_text()
    if re.search(ban,s,re.I):
        raise ValueError((p,re.search(ban,s,re.I)))
    if p.suffix=='.py':
        compile(s,str(p),'exec')
    if e in p.parents or p.name in ('task.toml','instruction.md'):
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
assert not (e/'docker-compose.yaml').exists()
assert (e/'Dockerfile').read_text().startswith('FROM bmebench-base-neuro-signal:arm64\n')
assert 'THRESHOLDS' not in (e/'CONTRACT.md').read_text()
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
assert (t/'solution/solve.sh').stat().st_mode&0o111
(a/'PUBLIC-HANDOFF.md').write_text('''# Public file manifest

SHA-256 values below use paths relative to the task root. Every file in the build context is included. All shipped files are text. The weights are numeric arrays keyed by module parameter name. No archives, symlinks, external URLs, author or paper identifiers, venue, personal accounts, hostnames, private paths or mirror addresses were found in file contents. The assigned task directory name is external to the build context. No private fixtures, solution or controls are copied into the image. One interface probe is included.

```text
'''+'\n'.join(public)+'\n```\n')
print('Verified',len(public),'public hashes')
