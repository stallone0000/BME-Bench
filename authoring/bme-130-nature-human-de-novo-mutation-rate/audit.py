from pathlib import Path
import re,hashlib,ast, json, subprocess
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
seed=json.loads((root/'seed_spec.json').read_text())
pdf=root/'paper.pdf'
info=subprocess.check_output(['pdfinfo',pdf],text=True)
assert int(re.search(r'^Pages:\s+(\d+)',info,re.M)[1])==seed['pdf_pages']==31
article=subprocess.check_output(['pdftotext',pdf,'-'])
assert article==(root/'paper.txt').read_bytes()
front=article.split(b'\f')[0].decode()
assert seed['title'] in ' '.join(front.split()) and seed['doi'] in front
assert f"Published online: 23 April {seed['pub_year']}" in front
assert seed['paper_url']==f"https://www.nature.com/articles/{seed['doi'].split('/')[1]}.pdf"
for path in [pdf,root/'paper.txt']:
    assert hashlib.sha256(path.read_bytes()).hexdigest() in (root/'PROVENANCE.md').read_text()
assert subprocess.check_output(['git','-C',root/'upstream-repo','remote','get-url','origin'],text=True).strip()==seed['repo_url']
contract=(t/'environment/CONTRACT.md').read_text()
grade=(t/'tests/grade.py').read_text()
assert '580-second wall clock starts before submission staging' in contract
assert '600 seconds' in contract and 'timeout_sec = 600.0' in (t/'task.toml').read_text()
assert 'time.monotonic()-start>580' in grade
assert grade.index('start=time.monotonic()') < grade.index('\n    stage()') < grade.index('p,y=sample(')
limits={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse((t/'tests/metrics.py').read_text()).body if isinstance(node,ast.Assign)}
rows=re.findall(r'^\| ([A-Za-z ]+) \| ([.0-9]+) \| ([.0-9]+) \|$',contract,re.M)
assert [(k,float(x),float(y)) for k,x,y in rows]==list(zip(limits['AXES'],limits['POOL'],limits['LOCAL']))
assert subprocess.check_output(['git','-C',str(root/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
assert all((root/key).is_symlink() and (root/key).resolve()==Path(seed['local_'+item]).resolve() for key,item in [('paper.txt','paper_txt'),('paper.pdf','paper_pdf'),('upstream-repo','repo_dir')])
bad=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|nature|doi\b|github|gitlab|arxiv|biorxiv|CEPH|porubsky|platinum|NA128|e12aca6|606142|08922-2|https?://'
authors='Porubsky Dashnow Sasani Logsdon Hallast Noyes Kronenberg Mokveld Koundinya Nolan Steely Guarracino Dolzhenko Harvey Rowell Grigorev Nicholas Oshima Lin Ebert Watkins Leung Hanlon McGee Pedersen Goldberg Happ Jeong Munson Hoekzema Chan Wang Knuth Garcia Fanslow Lambert Lee Smith Levy Mason Garrison Lansdorp Neklason Jorde Quinlan Eberle Eichler'.split()
bad+='|\\b('+'|'.join(authors)+')\\b'
manifest=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    text=p.read_text()
    assert not re.search(bad,str(p.relative_to(t))+' '+text,re.I),p
    if p.suffix=='.py': ast.parse(text)
    if p.suffix=='.sh':
        subprocess.run(['bash','-n',str(p)],check=True)
        assert p.stat().st_mode & 0o111
    if p.parent.name=='environment' or p.parent==t:
        manifest.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
assert len(manifest)==9
(root/'PUBLIC-HANDOFF.md').write_text("""# Public file integrity

The following SHA-256 manifest covers the full environment, instructions and task configuration. Paths are relative to the task root.

```text
"""+'\n'.join(manifest)+"""
```

The entire task tree was reviewed for provenance and anonymity. No paper title, author attribution, venue, publication or repository identifier, external link, personal account, host, internal path or group, or mirror URL was found. Only anonymous MIT terms accompany the source. No archives, symlinks, private controls, real family data, cached bytecode or hidden fixtures occur in the public files. The image contains the workspace code, a single interface smoke example, license and contract. The verifier and solution stay outside the build context. No GPU or Compose override is required.
""")
print(*manifest,sep='\n')
