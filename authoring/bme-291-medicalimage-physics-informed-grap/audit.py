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
verifier=ast.parse((T/'tests/run_verifier.py').read_text())
limits=next(ast.literal_eval(n.value) for n in verifier.body if isinstance(n,ast.Assign) and n.targets[0].id=='LIMITS')
limits['Pooled']=next(ast.literal_eval(n.value) for n in verifier.body if isinstance(n,ast.Assign) and n.targets[0].id=='POOLED_LIMITS')
for n in verifier.body:
    if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in {'EXPECTED_PREFIX_SHA256','EXPECTED_INTACT_SHA256'}:
        for name,h in ast.literal_eval(n.value).items():
            raw=(T/'environment'/name).read_bytes()
            if 'PREFIX' in n.targets[0].id:
                marker=b'# --- implementation ---\n'
                raw=raw[:raw.index(marker)+len(marker)]
            assert hashlib.sha256(raw).hexdigest()==h,name
rows={line.split('|')[1].strip():tuple(map(float,line.split('|')[2:-1])) for line in (T/'environment/CONTRACT.md').read_text().splitlines() if re.match(r'^\| (R\d+|Pooled) ',line)}
assert rows==limits and len(rows)==7 and all(len(v)==6 for v in rows.values())
(A/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

The task root contains eight public files including the empty package initializer. The public workspace contains the fixed pipeline, contract and a shape-only smoke check. The task tree contains plain text with no symlinks. The identity and provenance scan passed.

The contract defines a single reference velocity reconstruction with two wrapped complex acquisitions. Each slab and channel has five unknowns. Spatial registration and velocity rotation are separate. The supplied fold map names a donor in the same section. The donor contributes before masking, even where neither acquisition recorded it directly. The fixed diagnostics and the two entry points are unchanged.

Use six evaluation groups with 80 scored vessels each. Check every section for flux and every reconstruction for speed and no slip. Independently evaluate graph diagnostics and compare the stages and repeated calls. All 42 ceilings below the scoring definitions in the contract match the verifier. Jet is the RMS normalized axial error on the six fastest reference interior points per section. Blind covers interior nodes missing both channels. All six errors must pass for each group and for the pooled mean.

## SHA-256

```text
"""+'\n'.join(public)+'\n```\n')
print(len(public),'public files')
