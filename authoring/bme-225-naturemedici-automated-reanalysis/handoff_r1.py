from r1_results import a,e,t
import hashlib,re
paths=sorted(t.rglob('*'))
for f in paths:
    assert not f.is_symlink()
    if f.is_file():
        s=f.read_text()
        assert not re.search(r'(?i)welland|medrxiv|nature medicine|doi\.org|arxiv|github|/data/shared|/home/|spark-7873|shiqilong|hongyisen|mirror\.com|modelscope|talos|https?://|10\.1038|1b002ed54c|automated reanalysis of genomic data',s),f
        assert '\0' not in s
public=[f for f in paths if f.is_file() and (f.parent==t or f.parent.name=='environment')]
assert len(public)==9
assert len(list((t/'environment').iterdir()))==7
doc=(t/'environment/CONTRACT.md').read_text()
v=(t/'tests/verify_b.py').read_text()
for r in doc.splitlines():
    if re.match(r'^\| (A|B|C|D|Pooled) \|',r):
        assert repr([float(x) for x in r.split('|')[2:-1]]) in v
lines=[hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t)) for f in public]
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for round 1

The image contains seven text files from the environment directory. The task adds the short instruction and resource manifest. The smoke case checks only the interface. The public contract defines all three extension points, information boundaries, molecular observations, irreversible orders, numerical audits and loss ceilings.

The scan covered the entire task tree for publication identifiers, source links, account names, host paths and mirror references. All files are regular text. The MIT notice retains the required institutional copyright holder. Source records, calibration, seeds, controls and execution evidence stay outside the image.

## SHA-256 relative to the task root

```text
'''+ '\n'.join(lines)+'\n```\n')
print(len(public),'public files,',sum(p.is_file() for p in paths),'files in full tree')
