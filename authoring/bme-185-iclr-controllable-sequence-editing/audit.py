from pathlib import Path
import hashlib,zipfile,re,os
root=Path('tasks')/Path(__file__).resolve().parent.name
forbidden=re.compile(rb'controllable sequence editing|clef|mims-harvard|michelle.{0,5}li|kevin li|ektefaie|ying jin|yepeng huang|messica|tianxi cai|zitnik|iclr|github|gitlab|arxiv|biorxiv|2502\.03569|doi\.org|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://',re.I)
public=[]
for f in sorted(root.rglob('*')):
    assert not f.is_symlink()
    if not f.is_file():continue
    data=f.read_bytes()
    assert not forbidden.search(data),f
    if f.suffix=='.npz':
        with zipfile.ZipFile(f) as z:
            assert not z.comment
            for i in z.infolist():
                assert not i.extra and not i.comment
                assert not forbidden.search(i.filename.encode()+z.read(i))
    if f.suffix=='.py':compile(data,str(f),'exec')
    rel=f.relative_to(root)
    if rel.parts[0] in ('environment','instruction.md','task.toml'):
        public.append(hashlib.sha256(data).hexdigest()+'  '+str(rel))
Path(__file__).with_name('PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 2

SHA-256 paths are relative to the task root. The manifest covers every public file, including the CPU model checkpoint. The CPU image needs no GPU override.

Each study has three releases with irrevocable commitments. The contract defines the unobserved valve, reversible surface binding, chamber carryover, shared calibration, probe shapes and both neural replays. Six regimes have two independent studies apiece. Apply all five RMS limits per regime and across regimes. The fifth error array uses the committed bridge coordinates directly. The only public check is the placeholder interface example in `smoke.py`.

```text
'''+'\n'.join(public)+'''
```

The complete task tree was scanned for provenance, author identifiers, URLs, host and user names, shared paths and mirrors. No matches were found. The checkpoint contains numerical arrays only. Its member names and payloads were inspected and no path, account or provenance metadata was found. The workspace has one schema smoke fixture. Paper files, the repository link, calibration script, control harnesses and development records are private.
''')
print(*public,sep='\n')
