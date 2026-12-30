import re,hashlib,subprocess,shutil,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
task=Path('tasks')/root.name
src=root/'upstream-repo'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()=='60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079'
with tempfile.TemporaryDirectory() as d:
    work=Path(d)
    (work/task/'environment/models').mkdir(parents=True)
    subprocess.run(['python3',root/'extract.py'],check=True,cwd=d)
    p=task/'environment/models/operators.py'
    assert digest(work/p)==digest(p)
    print('Re-extraction matched',digest(p))
bad=re.compile(r'junzastar|self[-_]?p2ir|zhousongtang|/data/|/home/|labdata|arxiv|2504\.15152|ieeetmi|ieee|11016089|https?://|mirror|github|landmark-free preoperative|bingchen|pheng-ann|jialun|jing qin|jun zhou|kai wang|nvidia-dgx|bme-104|easy-pool|harbor-jobs',re.I)
public=[]
for path in sorted(task.rglob('*')):
    assert not path.is_symlink()
    if path.is_dir():
        continue
    assert path.is_file() and not bad.search(path.read_text()),path
    rel=path.relative_to(task)
    if rel.parts[0] in {'environment','instruction.md','task.toml'}:
        public.append(f'{digest(path)}  {rel}')
assert len(public)==10
print('No disallowed identifiers, symlinks or binary files found.')
(root/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 2

The ten public inputs below are relative to the task root. The environment is offline ARM64 with two CPUs and no GPU reservation. The public image contains the fixed operators, sequence adapter, two estimator stubs, contract and a small wiring check. The check does not execute an estimator or generate a graded sequence. The contract specifies the two exposure times, midpoint target, causal mechanical response, swept volume constraints, returned arrays and pooled, regime and sequence ceilings. Regime assignments, seeds, controls and validation results stay private.

A text and path review of the public inputs found no names of people, institution, publication, repository, mirror, private machine or account. All task files are regular text or empty. The verifier and reference are outside the Docker build context. The full private manifest is in `r2/freeze.sha256`.

```text
'''+'\n'.join(public)+'\n```\n')
