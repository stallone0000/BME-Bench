"""Use the released threshold logic on unmodified Docker metrics. Kept outside the solver image."""
import ast, sys, json, math, hashlib, pathlib
import numpy as np
import verify_suite as v

root=pathlib.Path('/evidence')
path=pathlib.Path(v.__file__)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def without_constants(source):
    m=ast.parse(source.read_text())
    for node in m.body:
        if isinstance(node,ast.Assign) and getattr(node.targets[0],'id','') in ('POOLED_THRESHOLDS','WORST_CASE_CEILINGS'):
            node.value=ast.Constant(None)
    # Earlier runs did not log the clean-panel mean that determines the new preview ceiling.
    for node in ast.walk(m):
        if isinstance(node,ast.FunctionDef) and node.name=='ceiling_for':
            node.body=[e for e in node.body if not (isinstance(e,ast.If) and ast.unparse(e.test)=="metric == 'preview_mae'")]
        if isinstance(node,ast.Dict):
            for i,k in enumerate(node.keys):
                if isinstance(k,ast.Constant) and k.value=='mean_clean_line':
                    node.keys.pop(i)
                    node.values.pop(i)
                    break
    return ast.dump(m)

versions=[path,root/'lock-v1/verify_suite.py',root/'lock-v2/verify_suite.py',root/'lock-v3/verify_suite.py',root/'lock-v4/verify_suite.py']
assert len(set(map(without_constants,versions)))==1
# Execute the per-scan loop and pooled calculation verbatim from the released verifier.
tree=ast.parse(path.read_text())
loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and ast.unparse(n.iter)=='WORST_CASE_CEILINGS')
pooled=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='len(valid_metrics) == len(REGIME_SPECS)')
def code(n):
    return compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec')
report={'shipped_verifier_sha256':digest(path),'only_limits_and_preview_normalization_changed':True,'runs':{}}
for label in sys.argv[1:]:
    f=root/label/'results.json'
    d=json.loads(f.read_text())
    log=(f.parent/'inputs.log').read_text()
    version=next(x for x in versions if digest(x)+'  verify_suite.py' in log)
    scans=d['cases'][3:15]
    assert [x['id'] for x in scans]==[s.name for s in v.REGIME_SPECS]
    cohort = 'dev'
    if 'independent' in label:cohort='independent'
    elif 'confirmation' in label:cohort='confirmation'
    elif 'validation' in label:cohort='validation'
    elif 'blind' in label:cohort='blind'
    elif 'holdout' in label:cohort='holdout'
    ref=root/('oracle/scored-'+cohort)/'results.json'
    gt={r['id']:r['metrics'] for r in json.loads(ref.read_text())['cases'][3:15]}
    fails={}
    other=[]
    new_pass=[x['passed'] for x in d['cases'][:3]+d['cases'][-2:]]
    for row in scans:
        ms=row.get('metrics')
        if ms is None:
            assert not row['passed']
            other.append(row['id'])
            new_pass.append(False)
            continue
        assert ms['half_fan']==(abs(v.REGIME_SPECS[scans.index(row)].off_u_frac)>.20)
        truth=gt[row['id']]
        if ms['preview_mae'] is not None:
            assert abs(ms['preview_mae']-truth['preview_mae']) < 1e-7
        if version!=path:
            assert 'mean_clean_line' not in ms
            ms['mean_clean_line']=truth['mean_clean_line']
        else:
            assert abs(ms['mean_clean_line']-truth['mean_clean_line']) < 1e-7
        old=[x for x in row['failures'] if ' > ceiling ' not in x and not x.startswith('Missing or nonfinite ')]
        if old: other.append(row['id'])
        env={**vars(v),'metrics':ms,'failures':[]}
        exec(code(loop),env)
        fails[row['id']]=env['failures']
        new_pass.append(not old and not fails[row['id']])
    env={**vars(v),'valid_metrics':[x['metrics'] for x in scans if 'metrics' in x], 'pooled_info':{}, 'pooled_fails':[]}
    exec(code(pooled),env)
    new_pass.append(not env['pooled_fails'])
    assert len(new_pass)==18
    report['runs'][label]=dict(original_sha256=digest(f),clean_mean_source_sha256=digest(ref),original_reward=d['reward'],verifier_sha256=digest(version),
        pooled=env['pooled_info'],pooled_failed=env['pooled_fails'],per_scan_failed=fails,other_failed_scans=other,
        release_pass_count=sum(new_pass),release_reward=float(all(new_pass)))
print(json.dumps(report,indent=2))
