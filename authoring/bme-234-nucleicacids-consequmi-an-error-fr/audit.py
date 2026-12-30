from pathlib import Path
import hashlib, re, json, zipfile
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
banned=r'(?i)ConSeqUMI|Nucleic Acids Research|medaka|JGEnglishLab|Zahm|Cranney|Gormick|Rondem|Schmitz|Himes|Justin G|bioRxiv|arXiv|gkaf1304|10\.1101|10\.1093|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
files=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file():continue
    rel=str(p.relative_to(t))
    raw=p.read_bytes()
    assert not re.search(banned,rel+raw.decode('latin1')),p
    if p.suffix=='.npz':
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                assert re.fullmatch('[xp][0-9]+.npy',name)
                assert not re.search(banned,z.read(name).decode('latin1'))
    if rel.startswith('environment/') or rel in ['instruction.md','task.toml']:
        files.append(hashlib.sha256(raw).hexdigest()+'  '+rel)
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
(a/'PUBLIC-HANDOFF.md').write_text("""# Anonymous public handoff · Round 1

The public specification is in instruction.md and environment/CONTRACT.md. The two extension signatures remain unchanged. During integrated evaluation the decoder receives the path table on its instance. Returned ID order now determines which records survive each capacity reduction. Direct decoder probes can omit the path table. The public smoke fixture only checks shapes and index type.

SHA-256 manifest relative to the task root. Includes the complete build context, instructions and configuration.

```text
"""+'\n'.join(files)+"""
```

The task tree passed the identity and provenance scan, including the numeric archive members. No paper citation, title, author, repository name or URL, personal account, host, shared path or mirror leaked. The unchanged corporate license identifies its steward as required. It contains no paper or repository attribution. The only public fixture is the interface check. The CPU image needs no package installation. No task file is a symlink.
""")
print(*files,sep='\n')
