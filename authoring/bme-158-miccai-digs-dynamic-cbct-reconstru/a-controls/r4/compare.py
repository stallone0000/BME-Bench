"""Apply frozen offline limits to unchanged measurements of the counterexample."""
from verify import *
def compare():
    paths=[a/'b-controls/r1-winner/cbct4d/ffd.py',a/'b-controls/r1-winner/cbct4d/reconstruct.py',a/'b-controls/r2_render_query.py',a/'b-controls-r3/r3_denoised_panel.py']
    for p in paths:
        local=Path('ctrl6',p.name)
        assert local.read_bytes()==p.read_bytes()
        assert 'tag_uv' not in local.read_text() and 'tag_valid' not in local.read_text()
    assert (t/'tests/phantom_sim.py').read_bytes()==Path('ortho.py').read_bytes()
    assert Path('cross.log').read_text().count('identical 32')==12
    def body(s):
        return s[:s.index('LIMITS_MEAN =')]+s[s.index('def scan_limit('):]
    assert body((t/'tests/run_verifier.py').read_text())==body(__import__('lock').src)
    for f in ['worker_runner.py','test.sh']:
        assert (t/'tests'/f).read_bytes()==Path('pilot',f).read_bytes()
    d=json.loads((a/'b-controls-r3/ctrl6-r1win-upgraded/results.json').read_text())
    records=d['cases'][4:16]
    assert d['reward']==1.0 and d['counts']['pass']==19
    means={k:sum(c['metrics'][k] for c in records)/12 for k in keys}
    misses=[k for k in keys if means[k]>cap['LIMITS_MEAN'][k]]
    failed={}
    from lock import exposures
    for c,nt in zip(records,exposures):
        m=c['metrics']
        m['nt']=nt
        assert m['preview_peak5']<=limit(cap,'preview_peak5',m)
        hits=[k for k in keys if m[k]>limit(cap,k,m)]
        if hits:failed[c['id']]=hits
    assert len(misses)>=2 and sum(len(x)>=2 for x in failed.values())>=4
    out=dict(source="B round 3 ctrl6-r1win-upgraded, unchanged live eligibility",means=means,
             failed_pooled=misses,failed_scans=failed,regraded_reward=float(not (misses or failed)))
    Path('b-regrade.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Full prior control',len(failed),'scans rejected, pooled',misses)
    return out
if __name__=='__main__':
    compare()
