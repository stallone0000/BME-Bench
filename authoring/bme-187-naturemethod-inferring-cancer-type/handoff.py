from pathlib import Path
import hashlib,re,tomllib,gzip
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
pattern=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|metient|nature methods|biorxiv|arxiv|doi.org|github|gitlab|Koyyalagunta|Quaid|Karuna|Morris|Ganesh|10\.1038|Inferring cancer type-specific|https?://'
files=[f for f in task.rglob('*') if f.is_file()]
for file in files:
    assert not file.is_symlink()
    assert not re.search(pattern,gzip.open(file,"rt").read() if file.suffix==".gz" else file.read_text(),re.I),file
public=sorted(f for f in files if f.parent==task or task/'environment' in f.parents)
assert len(public)==8
with open(root/'PUBLIC-HANDOFF.md','w') as dst:
    dst.write(f"""# Round 2 blind public handoff

Review one offline CPU task using only instruction.md, task.toml and environment/. The image targets ARM64 with two cores and no GPU request. The driver and supplied source prefixes are fixed. The two missing functions implement recurrence counts and cohort inference. The smoke fixture checks shapes only.

CONTRACT.md specifies the two marker panels, separate frequency requirements, one shared archive budget and the five serial tests. The archive is frozen before any readout. The grader assesses five posterior arrays and a forecast at the specified prefixes. Six pooled maxima and six regime ceilings all apply. No regime identifier or follow-up call is part of the interface.

## Public manifest

SHA-256 covers all eight files relative to the task root. The build context contains no private cases, results or solution.

```text
""")
    for f in public:
        dst.write(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(task)}\n')
    dst.write('```\n')
print(len(files),'files scanned including decompressed private bank,',len(public),'public files')
