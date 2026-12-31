from pathlib import Path
import re,hashlib,tomllib,json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=sorted(x for x in t.rglob('*') if x.is_file())
public=[f for f in files if f.parent in (t,t/'environment')]
assert all(not f.is_symlink() for f in t.rglob('*'))
for f in files:
    s=f.read_text()
    assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|https?://|arxiv|biorxiv|10\.1016|CMAME|117485|ambit|a software benchmark|comput(?:er)? meth',s,re.I),f
    if f.name!='NOTICE':
        assert not re.search(r'\b(Ar[oó]stica|Nolte|Brown|Gebauer|Karabelas|Jilberto|Salvador|Bucelli|Piersanti|Osouli|Augustin|Finsberg|Shi|Hirschvogel|Pfaller|Africa|Gsell|Marsden|Nordsletten|Regazzoni|Plank|Sundnes|Dede|Peirlinck|Vedula|Wall|Bertoglio)\b',s),f
    assert f.suffix not in ('.zip','.gz','.tar')
    if f.suffix=='.py':
        compile(s,str(f),'exec')
assert len(public)==7
assert (t/'solution/solve.sh').stat().st_mode & 0o111
assert (t/'tests/test.sh').stat().st_mode & 0o111
assert tomllib.loads((t/'task.toml').read_text())['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192)
assert (a/'upstream-repo/LICENSE').read_text() in (t/'tests/NOTICE').read_text()
lines=['# Public handoff','','The blind surface consists of the seven files below. Paths are relative to the task root. SHA-256 covers raw file bytes. The image contains only the base stack, contract, two solid modules and a shape-only smoke check. No GPU, downloads, archives, links, embedded fixtures or compose overrides.','','Review and automated scans found zero public provenance or anonymity leaks. All task files were checked for paths, mirrors, host and user identifiers. The private verifier distribution carries the required upstream copyright and MIT text in tests/NOTICE, outside the agent workspace. Keep that notice with the distribution. Keep tests and solution private.','','~~~text']
for f in public:
    lines.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t)))
lines.append('~~~')
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines)+'\n')
print('public hashes',len(public),'total files',len(files))
from check import cap
rows=[line.strip('|').split('|') for line in (t/'environment/CONTRACT.md').read_text().split('## Scoring')[1].splitlines() if line.startswith('|')][2:]
assert len(rows)==6 and [[float(row[k]) for row in rows] for k in (1,2)]==cap
for name,method in [('solid_kinematics_constitutive','identify'),('solid_material','response')]:
    raw=(t/'environment'/(name+'.py')).read_bytes()
    prefix=raw.split(('    def '+method+'(').encode())[0]
    assert hashlib.sha256(prefix).hexdigest() in (t/'tests/verify.py').read_text()
print('12 limits and both fixed digests verified')
