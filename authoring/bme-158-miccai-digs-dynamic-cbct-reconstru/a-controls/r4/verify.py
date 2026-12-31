"""Check the public contract, simulator parity and unrounded Docker receipts."""
from pathlib import Path
import json, ast, re, math, hashlib, tomllib
from lock import t,keys,tables,limit
a=Path('../..')
cap=tables(json.loads(Path('limits.json').read_text()))
def hashcheck(root,lines):
    for line in lines:
        digest, name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
def boundary():
    hashcheck(t,Path('frozen.sha256').read_text().splitlines())
    manifest=(a/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0].splitlines()
    hashcheck(t,manifest)
    assert {k.split('  ',1)[1] for k in manifest}=={'instruction.md','task.toml'}|{p.relative_to(t).as_posix() for p in (t/'environment').rglob('*') if p.is_file()}
    hashcheck(Path('r1_winner'),Path('../r1_winner/winner.sha256').read_text().splitlines())
    tree = ast.parse((t/'tests/run_verifier.py').read_text())
    statements=[n for n in tree.body if (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in cap) or (isinstance(n, ast.FunctionDef) and n.name=='scan_limit')]
    ns={}
    exec(compile(ast.Module(body=statements,type_ignores=[]),'limits','exec'),ns)
    doc=(t/'environment/CONTRACT.md').read_text()
    for name,limits in cap.items():
        assert ns[name]==limits
        for key,val in limits.items():
            if name.startswith('LIMITS'):
                row=f"| `{key}` | {cap['LIMITS_MEAN'][key]} | {cap['LIMITS_SCAN'][key]} |"
            else:
                label='Half-fan' if name.startswith('HALF') else ('High lag' if name.startswith('HIGH') else 'Short arc')
                row=f'| {label} | `{key}` | {val} |'
            if name=='SHORT_ARC_LIMITS' and key=='tracking_mm':
                row=row[:-2]+' × 47 / (N_t − 1) |'
            assert doc.count(row)==1,row
    for half_fan in (False, True):
        for short_arc in (False, True):
            for high in (False,True):
              for k in keys:
                for nt in (40,44,46,48,64):
                    assert limit(cap,k,dict(half_fan=half_fan,short_arc=short_arc,high_lag=high,nt=nt))==ns['scan_limit'](k,half_fan,short_arc,high,nt)
    assert (t/'environment/docker-compose.yaml').read_bytes()==Path('../../../../base-images/compose-templates/docker-compose.gpu.yaml').read_bytes()
    cfg=tomllib.loads((t/'task.toml').read_text())
    assert cfg['verifier']=={'timeout_sec':1200.0}
    assert cfg['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=1)
    delta=int(Path('unseen.offset').read_text())
    assert delta>0 and delta!=int(Path('calibration.offset').read_text())
    assert Path('unseen.offset').stat().st_mtime>Path('frozen.time').stat().st_mtime
    for p in (t/'tests').iterdir():
        s=p.read_text()
        if p.name=='phantom_sim.py':
            s,n=re.subn(r'            seed=(\d+),',lambda m:f'            seed={int(m[1])+delta},',s)
            assert n==12
        assert s==Path('unseen',p.name).read_text()
    print(len(manifest),'public files, 240 protocol combinations, all 12 seed changes, archive checked')
def receipt(tag):
    p=Path('results')/tag
    assert (p/'end.txt').exists()
    image_file='final-image.txt'
    assert (p/'image.txt').read_bytes()==Path(image_file).read_bytes()
    hashcheck(Path('.'),(p/'inputs.sha256').read_text().splitlines())
    if tag=='smoke':
        assert 'ALL PUBLIC SMOKE CHECKS PASSED.' in (p/'console.log').read_text()
        return
    v=p/'logs/verifier'
    d=json.loads((v/'results.json').read_text())
    assert d['counts']['total']==19 and len(d['cases'])==19
    assert d['reward']==float((v/'reward.txt').read_text())==float(tag.startswith(('dev','unseen')))
    return d
def score(d):
    assert all(x['passed'] for x in d['cases'])
    scans=[c['metrics'] for c in d['cases'][4:16]]
    metrics=d['cases'][-3]['metrics']
    assert len(scans)==12 and d['elapsed_sec']<=300
    for k in keys:
        average=sum(x[k] for x in scans)/12
        pooled=100*(1-average/cap['LIMITS_MEAN'][k])
        worst=100*(1-max(x[k]/limit(cap,k,x) for x in scans))
        for val,kind in ((pooled,'pooled'),(worst,'worst_scan')):
            assert math.isclose(val,metrics[kind+'_margins_pct'][k],abs_tol=1e-8)
            assert 15<=val<=24,(kind,k,val)
    print('Unrounded dual limits verified',round(d['elapsed_sec'],1))
if __name__=='__main__':
    import sys
    boundary()
    for tag in sys.argv[1:]:
        d=receipt(tag)
        if d and d['reward']: score(d)
