from pathlib import Path
import hashlib,re,ast
base=Path(__file__).resolve().parent
t=base.parent.parent/'tasks'/base.name
files=sorted(p for p in t.rglob('*') if p.is_file())
forbid=re.compile(r'github|gitlab|arxiv|bioRxiv|doi\b|zenodo|iclr|ignite-abd|se.diff|2511[.]09895|\b(wang|han|xu|luo|sun|yang)\b|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun',re.I)
rows=[]
for p in files:
    name=str(p.relative_to(t))
    data=p.read_text()
    assert not p.is_symlink() and not forbid.search(name+'\n'+data),name
    if p.suffix=='.py':
        ast.parse(data)
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        rows.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name)
print(len(rows),len(files))
(base/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 2

The public surface comprises the instruction, task manifest and full environment below. The entire task tree was checked as UTF-8 text, including verifier and reference files. No source publication identifiers, venue, author names, repository links, personal account names, host or group identifiers, shared paths or mirror addresses were found. No binary assets, bundled archives or symlinks ship. The sole public smoke is a zero-input shape and differentiation check. Keep the authoring directory, solution and tests out of the agent workspace.

## Review boundary

Use the contract for the complete interface and numerical acceptance criteria. The visit is the unit of causality. Each panel has ten ordered captures and a final unrecorded provocation. Verify that carryover spans the visit boundary, spatial sensitivity precedes channel loss, and the trainer uses the terminal state. Enforce six axes on each regime and the pooled means, including outer challenge response on a shared clock. Check all five commits per subject, including clean anatomical reconstruction on disconnected channels and the decoder gradient at each commit. The six immutable Python files are the engine, both package initializers, plant, frontal kernel and decoder. Only calibration and simulator_trainer are editable. No simulator weights or additional data are required.

## SHA-256 relative to task root

```text
'''+'\n'.join(rows)+'\n```\n')
