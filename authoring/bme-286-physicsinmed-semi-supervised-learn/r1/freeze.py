from pathlib import Path
import ast,hashlib
t=Path('../../tasks')/Path.cwd().name
s=(t/'environment/CONTRACT.md').read_text()
v=(t/'tests/verifier_core.py').read_text()
cut=v[v.index('METRIC_KEYS ='):v.index('# Physical constants')]
d={}
exec(cut,d)
for site,thresholds in [('pooled',d['POOLED_CEILING']),*d['SITE_CEILING'].items()]:
    row=next(line for line in s.splitlines() if line.startswith('| '+site.capitalize()+' |'))
    assert list(map(float,row.split('|')[2:-1]))==list(thresholds.values()),site
assert 'COHORTS = 10' in v and 'ten independent cohorts' in s
assert '540 s' in s and '1856 MiB' in s and 'total_sec <= 540.0' in v and 'peak_mib <= 1856.0' in v
files=sorted(f for f in t.rglob('*') if f.is_file())
Path('r1/locked.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t))+'\n' for f in files))
