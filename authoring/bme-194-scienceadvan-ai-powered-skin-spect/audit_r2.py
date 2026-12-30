from pathlib import Path
import hashlib,re,ast,tomllib
a = Path(__file__).resolve().parent
t = a.parents[1]/"tasks"/a.name
meta = tomllib.loads((t/'task.toml').read_text())
assert 'environment' not in meta['verifier'] and meta['environment']['gpus']==0
bad = rb'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|10\.1126|sciadv|science advances|Seidlitz|Garrel|Sellner|Katzenschlager|Fischer|Forst|Schmitt|Studier-Fischer|Weigand|Maier-Hein|Dietrich|AI-powered skin spectral|sepsis|2408\.09873|adw1968|biorxiv|doi\.org|doi:10\.'
hashes = []
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if not f.is_file(): continue
    data=f.read_bytes()
    assert f.suffix not in ('.gz','.zip','.pyc')
    assert not re.search(bad.lower(),data.lower()), f
    assert not any(s.encode() in data for s in ['Hölzl','Hölle','HöLzl'])
    if f.suffix=='.py': ast.parse(data)
    if f.relative_to(t).parts[0] in ('environment','instruction.md','task.toml'):
        hashes.append(hashlib.sha256(data).hexdigest()+'  '+str(f.relative_to(t)))
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 2

The public task covers a split-arm paired acquisition with dose-dependent oxygen loss, return deformation and filter drift. Charge and delayed light both persist through turnaround. Each of the four regimes has 24 pairs and its own ceilings in addition to the pooled ceilings. All physical constraints apply over the whole field. The full specification is in environment/CONTRACT.md. The unchanged driver calls both extension points. Score the two native endpoint maps separately through the frozen encoder and require all pooled and local limits. The smoke fixture only checks interface compatibility.

The table below covers every public file relative to the task root. SHA-256 was computed on file bytes. The whole task tree including uncompressed model bytes was scanned for the prohibited identity and host terms, paper identifiers, author surnames, title, venue, repository links and mirrors. No matches. Public text manually reviewed. The required institutional MIT notice is retained. The model payload contains tensor values only. No source links, patient data, archives or symlinks are included. CPU-only build, one generated interface smoke, no hidden test data in the image.

```text
'''+ '\n'.join(hashes)+'\n```\n')
print(len(hashes),'public files')
