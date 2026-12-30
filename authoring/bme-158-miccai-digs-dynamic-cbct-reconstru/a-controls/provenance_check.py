"""Cross-check task boundary, Rollout 1 installation and verification receipts."""
from pathlib import Path
import json,hashlib
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
def manifest(root,lines):
    n=0
    for line in lines:
        digest,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
        n+=1
    return n
assert manifest(w,(w/'frozen.sha256').read_text().splitlines())==8
report=(w.parent/'PUBLIC-HANDOFF.md').read_text()
listed=report.split('```text\n')[1].split('```')[0].splitlines()
expected=[p.relative_to(task).as_posix() for p in task.rglob('*') if p.is_file() and (p.relative_to(task).parts[0] in ('environment','task.toml','instruction.md'))]
assert sorted(expected)==sorted(x.split('  ',1)[1] for x in listed)
print(manifest(task,listed),'files verified in public image context and task prompt/configuration')
winner=w/'r1_winner'
assert manifest(winner,(winner/'winner.sha256').read_text().splitlines())==3
assert json.loads((winner/'archived_results.json').read_text())['reward']==1
assert (w/'oracle/locked/image.txt').read_text()==(w/'oracle/smoke/image.txt').read_text()
assert 'ALL PUBLIC SMOKE CHECKS PASSED' in (w/'oracle/smoke/console.log').read_text()
print('Frozen tests and contract, prior winner and final smoke verified.')
# Compare published limits against the exact evaluator definition in isolation.
import ast, math
tree=ast.parse((task/'tests/run_verifier.py').read_bytes())
defs=[n for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in ('LIMITS_MEAN','LIMITS_SCAN','SHORT_ARC_LIMITS','HALF_FAN_LIMITS') or isinstance(n,ast.FunctionDef) and n.name=='scan_limit']
ns={}
exec(compile(ast.Module(body=defs,type_ignores=[]),'limits','exec'),ns)
contract=(task/'environment/CONTRACT.md').read_text()
for key,(avg,worst) in json.loads((w/'limits.json').read_text()).items():
    assert f'| `{key}` | {avg} | {worst} |' in contract
    assert ns['LIMITS_MEAN'][key]==avg
    for fan in [False,True]:
        for short in [False,True]:
            expected=worst
            if fan: expected={'heldout_proj_nrmse_pct':1.42,'tracking_mm':1.48,'jac_det_mae':.029}.get(key,expected)
            if short: expected={'tracking_mm':.94,'jac_det_mae':.0148,'preview_peak5':.015}.get(key,expected)
            assert ns['scan_limit'](key,fan,short)==expected,(key,fan,short)
assert '**1.42%**' in contract and '**1.48 mm**' in contract and '**0.029**' in contract and '**0.94 mm**' in contract
assert '**0.015**' in contract and '**0.0148**' in contract
source=(task/'tests/run_verifier.py').read_text()
assert source.index('preview_peak5 <= scan_limit(')<source.index('np.savez(scan_npz_path')
print('Contract and verifier match for all 24 metric/protocol combinations.')
