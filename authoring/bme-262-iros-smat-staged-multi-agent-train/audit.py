from pathlib import Path
import hashlib,json,runpy,re,tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name

public=[t/'instruction.md',t/'task.toml',*sorted((t/'environment').rglob('*'))]
assert tomllib.loads(public[1].read_text())['environment']['gpus']==0
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(rb'smat|yuan|androwis|xianlian|zhou|iros|arxiv|biorxiv|doi\.org|2603\.07618|github|gitlab|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|co-adaptive exoskeleton control',f.read_bytes(),re.I),f
hashes=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t))+'\n' for f in public if f.is_file())
(a/'PUBLIC-HANDOFF.md').write_text("""# Public handoff, Round 1

The public task comprises the files listed below. The CPU image uses the authorized robotics base. The only public check exercises two passive frames. The workspace contains no simulation cases, seed files, reference solution or grader. Model assets contain a flat numeric weight array and a two-column stride. The environment, instructions, task metadata and binary assets were checked for identifying strings, local paths and mirrors. Distribution attribution remains with the private documentation.

## SHA-256, relative to the task root

```
"""+hashes+"""```
""")
print(hashes)
