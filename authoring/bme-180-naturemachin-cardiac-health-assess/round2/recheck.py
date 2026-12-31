"""Independently evaluate full-precision Docker measurements against frozen limits.
This script never edits a verifier receipt.
"""
import ast
from pathlib import Path
from summary import data

def literals(root):
    body=ast.parse(Path(root,'tests/verify.py').read_text()).body
    return {node.targets[0].id:ast.literal_eval(node.value) for node in body
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
            and node.targets[0].id in ('AXES','CEILINGS')}

def verify_snapshots():
    # Check that the actual forward model, grader, oracle and workspace
    # differ only by five numerical ceilings in verify.py and the public table.
    prev=Path('calibration3/frozen')
    new=Path('frozen')
    for p in prev.rglob('*'):
        if not p.is_file():continue
        current=new / p.relative_to(prev)
        modified=p.read_bytes()
        if p.name in ('verify.py','CONTRACT.md'):
            for a,b in [(b'23.81',b'24.45'),(b'41.85',b'41.55'),(b'21.45',b'21.16'),
                        (b'29.35',b'28.76'),(b'39.49',b'40.24')]:
                assert modified.count(a)==1
                modified=modified.replace(a,b)
        assert modified==current.read_bytes(),current
    final=literals(new)
    before=literals(prev)
    assert final['AXES']==before['AXES']
    return final,before

def verify_metrics(run,final,before):
    assert len(run['metrics'])==11
    for name,metrics in run['metrics'].items():
        assert list(metrics)==final['AXES']
        for i,(axis,measure) in enumerate(metrics.items()):
            value=measure['value']
            cap=final['CEILINGS'][name][i]
            assert measure['limit'] in [cap,before['CEILINGS'][name][i]]
            assert (value<=cap)==measure['passed']==(value<=measure['limit']),(name,axis,measure)
    assert all(c['passed'] for c in run['cases'])==(run['counts']['fail']==0)
    return True

if __name__=='__main__':
    final,before=verify_snapshots()
    for n in ['r1_winner','standalone_bypass','strong_competent_baseline','continuous','decoupled_or_static',
              'development-1','development-2','confirmation-1','confirmation-2']:
        r=data(n+'.log')
        verify_metrics(r,final,before)
        assert r['counts']['total']==80
        assert any('committed 36864/36864' in c.get('detail','') for c in r['cases'])
        print(n,'all 66 decisions verified with final ceilings')
        for row,axes in r['metrics'].items():
            for i,(axis,measure) in enumerate(axes.items()):
                cap=final['CEILINGS'][row][i]
                if cap!=measure['limit']:
                    print(row,axis,'value',measure['value'],'previous',measure['limit'],'final',cap,'passed',measure['passed'])
