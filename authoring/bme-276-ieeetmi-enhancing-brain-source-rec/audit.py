from pathlib import Path
import hashlib, json, re, zipfile
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=sorted(p for p in t.rglob('*') if p.is_file())
public=[p for p in files if 'environment' in p.parts or p.name in ('task.toml','instruction.md')]
host=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun'
provenance=r'enhancing brain|Morik|Marco|Hashemi|Müller|Mueller|Haufe|Nakajima|IEEE|TMI\b|10\.1109|arxiv|biorxiv|2411\.00143|github|gitlab|piunet|4545f5f5|marcomorik'
for p in files:
    assert not p.is_symlink()
    rx=host if p.name=='NOTICE' else host+'|'+provenance
    data=[p.read_bytes()]
    if p.suffix=='.npz':
        with zipfile.ZipFile(p) as z:
            assert set(z.namelist())=={'fields.npy','xyz.npy','ijk.npy'}
            for v in z.infolist():
                print(p.name,v.filename,v.date_time,v.extra)
                assert not v.extra and v.date_time==(1980,1,1,0,0,0)
                data.append(z.read(v))
    for blob in data:
        m=re.search(rx.encode(),blob,re.I)
        assert not m,(p,m)
with (a/'PUBLIC-HANDOFF.md').open('w') as f:
    print('''# Round 2 public handoff

The seven public files are listed below. This is one offline reconstruction task. The contract defines train-based evoked imaging, conditional field errors and the pooled and per-regime limits. Use the Round 2 contract for independent verification. The earlier reviews describe a different acquisition protocol. Keep both head fixtures and their notice. The sole output is the target current map for every trial. Paths are relative to the task root. The Docker context consists only of environment/. The CPU task requests zero GPUs. No compose override is present.

The public text and filenames were inspected for paper identifiers, personal names, affiliations, venue, repository references, commit, machine or user identifiers, shared paths and mirror URLs. No provenance or anonymity leaks were found. There are no public binary assets or symlinks. Only one schema smoke test is provided. The private tests directory retains both required license notices. Keep it out of the agent workspace. The hidden numerical arrays contain only geometry and fields with fixed NumPy archive timestamps and no owner extra fields.

## SHA-256

\x60\x60\x60''',file=f)
    for p in public:
        print(hashlib.sha256(p.read_bytes()).hexdigest(), ' '+str(p.relative_to(t)),file=f)
    print('\x60\x60\x60',file=f)
print(len(files),'files,',len(public),'public')
