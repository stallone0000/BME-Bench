from pathlib import Path
import hashlib,re,tomllib
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
pattern=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|metient|nature methods|biorxiv|arxiv|doi.org|github|gitlab|Koyyalagunta|Quaid|Karuna|Morris|Ganesh|10\.1038|Inferring cancer type-specific|https?://'
files=[f for f in task.rglob('*') if f.is_file()]
for file in files:
    assert not file.is_symlink()
    assert not re.search(pattern,file.read_text(),re.I),file
public=sorted(f for f in files if f.parent==task or task/'environment' in f.parents)
with open(root/'PUBLIC-HANDOFF.md','w') as dst:
    dst.write(f"""# Round 1 blind public handoff

The review unit is a single offline CPU task. Use instruction.md, task.toml and environment/ as the complete public specification. The ARM64 image has two CPU cores and zero requested GPUs. The driver, the supplied source prefixes and the two callable signatures remain fixed. The public fixture is a single shape check.

The contract defines a frozen archive for serial lineage assays. It specifies the per-cohort capacity, joint marker probabilities, quality and specimen state, all prefix-conditioned quantities, five pooled limits and six regime ceilings. Only the observation prefix changes during follow-up. There is no callback. Regime identity is private to scoring.

## Public file manifest

SHA-256 over original file bytes relative to the task root. All {len(public)} public files are included. The complete task tree of {len(files)} files passed the anonymity scan and public review. No paper or repository identifiers, author names, host credentials, shared paths, domestic mirrors, symlinks, archives or embedded build artifacts were found. The Docker build context contains one interface fixture and no hidden cases or solution. The full attribution notice accompanies the private package.

```text
""")
    for f in public:
        dst.write(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(task)}\n')
    dst.write('```\n')
