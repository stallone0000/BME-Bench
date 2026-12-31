import hashlib,pathlib,re,ast,tomllib
A=pathlib.Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
bad=r'Julian|\bSuk\b|Alblas|Hutten|Wiegman|Brune\b|Ooij|Wolterink|sukjulian|medical image analysis|physics.informed.graph.neural|arxiv|biorxiv|10\.1016|2408\.07110|git(hub|lab)|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://'
public=[]
for f in sorted(T.rglob('*')):
    assert not f.is_symlink()
    if f.is_file():
        path=f.relative_to(T)
        s=f.read_text()
        assert not re.search(bad,str(path)+' '+s,re.I),path
        if f.suffix=='.py': ast.parse(s)
        if path.parts[0] in ['instruction.md','task.toml','environment']:
            public.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {path}')
assert tomllib.loads((T/'task.toml').read_text())['environment']['gpus']==0
limits=ast.literal_eval((T/'tests/limits.py').read_text().split('=',1)[1].strip())
rows=[list(map(float,line.split('|')[2:-1])) for line in (T/'environment/CONTRACT.md').read_text().splitlines() if re.match(r'^\| (R\d+|Pooled) ',line)]
assert rows==limits and len(rows)==13
(A/'PUBLIC-HANDOFF.md').write_text("""# Public file manifest

Paths are relative to the task root. All public files are listed including the empty package initializer. The full task tree was inspected as plain text. No publication identifiers, author credits, repository links, private identities, host labels, internal storage paths or mirror addresses were found. No archives or symlinks are packaged. Only the tiny schema smoke and the fixed pipeline accompany the public contract. The limits below the contract's metric definitions match the verifier exactly. Keep provenance and the original copyright notice in the accompanying private authoring records.

## SHA-256

```text
"""+'\n'.join(public)+'\n```\n')
print(len(public),'public files')
