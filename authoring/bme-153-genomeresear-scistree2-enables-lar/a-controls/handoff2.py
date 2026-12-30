from pathlib import Path
import hashlib, io, re, zipfile
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
public=[task/'instruction.md',task/'task.toml']+sorted(p for p in (task/'environment').rglob('*') if p.is_file())
forbidden=re.compile(rb'scist|stells|cellcoal|sifit|monovar|\bscite\b|gusfield|https?://|/home/|/data/shared|zhousongtang|github|gitlab|bitbucket|doi\.org|arxiv|mirrors?\.|spark-7873|genome research|Haotian|Yiming|Teng Gao|Yufeng|haz19024|10\.1101|gr\.280542|a11dd471|bme-153',re.I)
files=[p for p in task.rglob('*') if p.is_file()]
for f in files:
    assert not f.is_symlink() and f.suffix not in ('.pyc','.o','.so')
    buf=f.read_bytes()
    if f.suffix=='.npz':
        with zipfile.ZipFile(io.BytesIO(buf)) as z:
            buf=b' '.join(z.read(k) for k in z.namelist())
    assert not forbidden.search(buf+str(f.relative_to(task)).encode()), f
print('scanned',len(files),'public',len(public),'hits 0')
s="""# Public handoff · Round 2

The public task consists of the files listed below. The executable specification is in `environment/CONTRACT.md`. The environment is offline Linux ARM64 with two CPUs and 4096 MiB memory. The wall budgets are 3600 seconds for the agent and 1500 seconds for verification.

A single submission reconstructs a binary lineage from reads, produces genotype calls and parent decompositions, then monitors serial plasma libraries using the frozen singlet matrix. The native engine also accepts direct probability inputs. Named and numeric initial trees are both legal outputs of initialisation. A warm start always uses 1-based numeric labels.

For independent verification, the public contract defines the CLI and message formats, recurrence, six axes, pooled limits, per-case limits and replay checks. Only the selected counts are visible at each draw. A design belongs to one atlas across series. The singlet order follows the original input columns. The 32-site panel uses original row indices even in subsequent 8-probe requests.

Each atlas has 96 series of 12 draws. The 32-site choice persists across series. Each series restores three aliquots per site. The first four requested positions sample the fraction with 56% index contribution to the tumour signal and the last four sample the fraction with 24%. The two lesions have independent founder processes. A funded request spends one aliquot even on failure. Depleted requests still occupy slots and return zero counts. Only the index lesion contributes to the target. Both committed burden and the subset of burden measurements from draws 9 through 12 have separate limits alongside the influx limits. Each limit applies to the pooled suite and each of the four regimes as specified in the contract.

The public smoke check exercises two tiny interface fixtures. It contains no serial workload or hidden labels. The listed public files were scanned for source identifiers, personal paths, repository links and mirror domains, including the uncompressed fixture arrays. No matches were found.

## Public files

| SHA-256 | Relative path |
|---|---|
"""
for f in public:
    s+=f'| `{hashlib.sha256(f.read_bytes()).hexdigest()}` | `{f.relative_to(task)}` |\n'
(here.parent/'PUBLIC-HANDOFF.md').write_text(s)
