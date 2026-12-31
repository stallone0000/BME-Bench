import re, hashlib, json, tomllib, ast
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
bad=re.compile(r'spinflowsim|Grussu|Grigoriou|Voronova|Serna|Bernatowicz|fieremans|novikov|simonetti|ros[oó]n|escobar|vieito|nuciforo|toledo|garralda|sala.llonch|palombo|perez.lopez|medical image analysis|github|gitlab|arxiv|biorxiv|medrxiv|\bdoi\b|10\.1016|10\.1101|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|PLACEHOLDER',re.I)
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    s=p.read_text()
    assert not p.is_symlink() and not bad.search(s), (p,bad.search(s))
    if p.suffix=='.py': ast.parse(s)
    assert p.suffix not in ['.zip','.gz','.bin','.pyc']
config=tomllib.loads((t/'task.toml').read_text())
assert config['environment']=={'cpus':2,'memory_mb':4096,'storage_mb':8192}
assert config['verifier']=={'timeout_sec':600.0}
contract=(t/'environment/CONTRACT.md').read_text()
rows=[s.split('|') for s in contract.splitlines() if s.startswith('| ') and s.endswith(' |') and s.split('|')[-2].strip()[0].isdigit()]
grade=(t/'tests/verifier.py').read_text()
workload=(t/'tests/workload.py').read_text()
assert len(rows)==6
for name,col in [('POOLED',-3),('PEAK',-2)]:
    limits=ast.literal_eval(re.search(name+r'_CEILINGS = (\{.*?\})',workload,re.S).group(1))
    assert list(limits)==['f','d','U','dC','R','gain']
    assert list(limits.values())==[float(s[col]) for s in rows]
marker=b'    # BEGIN EXTENSION\n'
prefix=(t/'environment/syn.py').read_bytes().split(marker)[0]+marker
assert len(prefix)==13895 and hashlib.sha256(prefix).hexdigest() in grade
assert (t/'solution/extension.inc').read_bytes().startswith(marker)
compile(prefix[:-len(marker)]+(t/'solution/extension.inc').read_bytes(),'syn.py','exec')
assert grade.replace('acq_seed = 700000 ','acq_seed = 9162713 ').replace('default_rng(20260799)','default_rng(9162789)')==(a/'repair/fresh-verifier.py').read_text()
assert grade.replace('acq_seed = 700000 ','acq_seed = 62131025 ').replace('default_rng(20260799)','default_rng(62131027)')==(a/'repair/holdout-verifier.py').read_text()
assert grade.replace('acq_seed = 700000 ','acq_seed = 3801746 ').replace('default_rng(20260799)','default_rng(3801748)').replace('40000 + n ', '3801750 + n ')==(a/'repair/stress-verifier.py').read_text()
def without_limits(s):
    return re.sub(r'(POOLED|PEAK)_CEILINGS = \{.*?\}', '',s,flags=re.S)
assert without_limits(workload)==without_limits((a/'repair/original-workload.py').read_text())
header="""# Blind handoff

SHA-256 over exact public bytes, paths relative to task root. Includes every environment file, instruction and configuration. The complete task tree was scanned, including the non-public solution and verifier. No paper title, personal author name, publication venue, article identifier, repository link, listed host/user/group identifier, shared host path, mirror address, hidden archive or source symlink was found. The institutional copyright and noncommercial share-alike license remain. The separate private provenance record lists the source authors and release. Only one miniature smoke fixture ships. The full-size geometries and acquisitions stay outside the build context.

| File | SHA-256 |
|---|---|
"""
for p in files:
    if p.parent==t or t/'environment' in p.parents:
        header+=f'| `{p.relative_to(t)}` | `{hashlib.sha256(p.read_bytes()).hexdigest()}` |\n'
(a/'PUBLIC-HANDOFF.md').write_text(header)
print('audit passed',len(files),'files')
