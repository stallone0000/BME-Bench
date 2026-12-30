from pathlib import Path
import ast,hashlib,re,tomllib
base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
contract=(task/'environment/CONTRACT.md').read_text()
verifier=(task/'tests/run_verifier.py').read_text()
axes=[row.split('|') for row in contract.split('## Binary acceptance')[-1].splitlines() if re.match(r'^\| (Target|Motion|Distal|Interim|Heat)',row)]
assert len(axes)==5
for index,a in enumerate(('MEAN_CAPS','CASE_CAPS')):
    vals=re.search(a+r' = dict\(zip\(AXES, (.*)\)\)',verifier)[1]
    caps=ast.literal_eval(vals)
    assert caps==tuple(float(row[index+3]) for row in axes)
    print(a,caps)
cfg=tomllib.loads((task/'task.toml').read_text())
assert cfg['verifier']['timeout_sec']==600 and cfg['environment']['cpus']==2
for x in ('13.8','12.9','10.4','7.5','65','3072','60','30','25','1e-9','2e-7','2e-6','1e-8','1e-12','1.37','0.91','1.04','2.5'):
    assert x in verifier and x in contract,x
for p in (task/'environment').rglob('*'):
    if not p.is_file():continue
    blob=p.read_bytes()
    if p.name in ('SimuPT.py','Optimisation.py','SVB.py'):
        blob=blob.split(b'        raise NotImplementedError')[0]
    assert hashlib.sha256(blob).hexdigest() in verifier,p
print('Public hash, prefix and numeric cross-checks passed')
