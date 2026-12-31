import ast, pathlib, re, secrets, shutil, sys
root=pathlib.Path.cwd().parent
src=root.parents[1]/'tasks'/root.name/'tests'
dst=pathlib.Path(sys.argv[1])
shutil.copytree(src,dst)
gen=dst/'generator.py'
s=gen.read_text()
for mode in ['REGIME_SEEDS','PREP_SEEDS']:
    old=re.search(mode+' = ({[^}]+})',s)[1]
    seeds={reg:secrets.randbits(56) for reg in ast.literal_eval(old)}
    print(mode,seeds)
    s=s.replace(old,repr(seeds))
gen.write_text(s)
