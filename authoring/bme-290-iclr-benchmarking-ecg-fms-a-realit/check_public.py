from pathlib import Path
import hashlib,sys,re
a=Path(__file__).resolve().parent
t=Path("tasks")/a.name
sys.path.insert(0,'scripts')
import audit_bmebench_40 as audit
hits,stats=audit.vag.scan_path(t,max_hits=50)
print(hits,stats)
assert not [h for h in hits if not h.startswith("[TOML_AUTHOR]")]
assert 'author_name = "BME-Bench"' in (t/"task.toml").read_text()
print("BME-specific metadata and content rules applied")
regex=re.compile(r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|Al-Masud|Lopez Alcaraz|Strodthoff|arxiv|2509\.25095|ai4health|benchmarking ECG|clinical tasks|openreview|github|gitlab|https?://|238409835ef55",re.I)
public=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if not f.is_file(): continue
    s=f.read_text()
    for pat in (regex,audit.EXTRA_LEAK_RE,audit.VENUE_LEAK_RE):
        found=pat.search(s)
        assert not found,(f,found.group(0))
    name=f.relative_to(t)
    if name.parts[0] in ('environment','instruction.md','task.toml'):
        public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(name))
(a/'PUBLIC-HANDOFF.md').write_text('''# Day-one public handoff

The release anonymity scan and a separate check of file contents across the full task found no provenance or identity leaks. The task contains no archives, symlinks, user paths, mirror references or remote resources. The model parameters are plain numeric JSON keyed by tensor names. Only one smoke record is present. Source attribution and evaluation evidence stay in authoring.

## SHA-256 relative to task root

```text
'''+'\n'.join(public)+'\n```\n')
print(len(public),'public files')
