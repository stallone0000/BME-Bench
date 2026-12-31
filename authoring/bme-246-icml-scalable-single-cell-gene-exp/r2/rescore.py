"""Verify frozen source equivalence and apply final ceilings to original, unrounded Docker measurements."""
import ast,hashlib,json
from pathlib import Path
d=Path('/evidence')
def signature(path):
    tree=ast.parse(path.read_text())
    data={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            key=node.targets[0].id
            if key in ('CEILINGS','EXPECTED_UNCHANGED_SHA256'):
                data[key]=ast.literal_eval(node.value)
                node.value=ast.Constant(None)
    return ast.dump(tree),data['CEILINGS'],data['EXPECTED_UNCHANGED_SHA256']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
code,limits,hashes=signature(Path('/tests/verify.py'))
for f,h in hashes.items():
    assert sha(Path('/workspace')/f)==h
for version in ['v1','v2','v3','v4']:
    old,c,h=signature(d/version/'verify.py')
    assert code==old
    assert h['CONTRACT.md']==sha(d/version/'CONTRACT.md')
    assert {**h,'CONTRACT.md':hashes['CONTRACT.md']}==hashes
    for line in (d/version/'frozen.sha256').read_text().splitlines():
        digest,name=line.split()
        if name.startswith('environment/') and not name.endswith('CONTRACT.md'):
            if not name.endswith('Dockerfile'):
                assert sha(Path('/workspace')/Path(name).name)==digest
        if name.startswith('solution/') or name=='tests/test.sh':
            assert sha(Path('/')/name)==digest
print('Identical grader AST excluding published limits and contract digest. Unchanged executable inputs.')
report={}
for name in ('r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
    result=json.loads((d/(name+'.json')).read_text())
    assert result['reward']==0 and result['families']['integrity_and_contract_surface']['passed']
    failed=[c['name'] for c in result['cases'] if not c['passed'] and 'ceiling' not in c['name']]
    metric={}
    if name!='nop':
        assert len(result['regime_metrics'])==5
        for row,measurements in result['regime_metrics'].items():
            assert len(measurements)==6
            metric[row]={}
            for (key,m),limit in zip(measurements.items(),limits[row]):
                val=m['value']
                metric[row][key]=dict(value=val,ceiling=limit,passed=val<=limit,headroom_pct=100*(1-val/limit))
    bad={r:[k for k,m in v.items() if not m['passed']] for r,v in metric.items()}
    if name=='standalone_bypass':
        assert not any(bad.values()) and 'upstream_hooks_and_immutability' in failed
    elif name!='nop':
        assert not failed and all(bad.values())
    reward=float(not failed and not any(bad.values()))
    print(name, reward, {r:len(v) for r,v in bad.items()},'other failures',len(failed))
    assert not reward
    report[name]=dict(source=name+'.json',sha256=sha(d/(name+'.json')),reward=reward,other_failures=failed,failed_metrics=bad,regime_metrics=metric)
(d/'control-recheck.json').write_text(json.dumps(report,indent=2)+'\n')
