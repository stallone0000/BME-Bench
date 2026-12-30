"""Check public quality tables and evaluator constants without importing solutions."""
import ast, re, tomllib
from pathlib import Path
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
doc=(task/'environment/CONTRACT.md').read_text()
checks={}
for item in ast.parse((task/'tests/run_verifier.py').read_text()).body:
    if isinstance(item,ast.Assign) and item.targets[0].id in ('SERIAL','ENGINE','BATCH'):
        checks[item.targets[0].id]=({k.arg:ast.literal_eval(k.value) for k in item.value.keywords} if isinstance(item.value,ast.Call) else ast.literal_eval(item.value))
def parse(row):
    return tuple(map(float,re.findall(r'\d+\.\d+',row)))
atlas=[parse(row) for row in doc.splitlines() if re.match(r'^\| [1-4]\. ',row)]
serial=[parse(row) for row in doc.split("## 6.3 Serial metrics")[-1].splitlines() if re.match(r'^\| (Pooled|Dilution|Retention|Replacement|Slow turnover) \| 0\.',row)]
assert atlas==[*checks['BATCH'].values(),*checks['ENGINE']]
assert serial==list(checks['SERIAL'].values())
assert sum(map(len,atlas+serial))==27
toml=tomllib.loads((task/'task.toml').read_text())
assert toml['verifier']['timeout_sec']==1500 and toml['agent']['timeout_sec']==3600
assert not toml['environment']['allow_internet']
print('PASS all 27 published quality bounds agree with executable constants')
