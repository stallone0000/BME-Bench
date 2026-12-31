import json, shutil, sys, secrets, pathlib, re
name=pathlib.Path(sys.argv[1])
original=pathlib.Path(sys.argv[2])
shutil.copytree(original, name)
gen=name/'generator.py'
s=gen.read_text()
old=re.search('REGIME_SEEDS = ({[^}]+})',s)[1]
import ast
seeds={reg:secrets.randbelow(1<<48) for reg in ast.literal_eval(old)}
print(name,seeds)
gen.write_text(s.replace(old,repr(seeds)))
