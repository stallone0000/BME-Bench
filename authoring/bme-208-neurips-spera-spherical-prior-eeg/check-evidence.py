from pathlib import Path
import json, re, sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
folder=a/'logs/r1-final'
names=['voltage','latent','relation','power','clock','contact']
groups=['mobile','frontal','sparse','traction','pooled']
def data(run):
    return json.loads((folder/run/'results.json').read_text())
def scores(run):
    return {row['name']:row for row in data(run)['cases'] if 'ceiling' in row}
def reward(run):
    return float((folder/run/'reward.txt').read_text())
def check(holdout):
    dev=(t/'tests/verify.py').read_text()
    fresh=(a/holdout/'verify.py').read_text()
    assert re.sub(r'SEED = \d+','SEED = 0',dev)==re.sub(r'SEED = \d+','SEED = 0',fresh)
    assert dev!=fresh and (a/holdout/'test.sh').read_bytes()==(t/'tests/test.sh').read_bytes()
    doc=(t/'environment/CONTRACT.md').read_text()
    for base, repeated in [('dev', 'dev-repeat'), (holdout, 'fresh-repeat')]:
        source=t/'tests' if base=='dev' else a/base
        for fn in ('verify.py','test.sh'):
            assert (source/fn).read_bytes()==(a/repeated/fn).read_bytes()
        left,right=base+'-oracle',repeated+'-oracle'
        assert data(left)['cases']==data(right)['cases']
        assert data(left)['summary']['pooled_scores']==data(right)['summary']['pooled_scores']
    for run in ['dev-oracle',holdout+'-oracle','dev-repeat-oracle','fresh-repeat-oracle']:
        log=(folder/run/'log').read_text()
        elapsed=int(re.search(r'elapsed (\d+)',log)[1])
        rows=scores(run)
        assert data(run)['summary']['recordings_evaluated']==320
        assert reward(run)==1 and data(run)['counts']['fail']==0 and len(rows)==30
        assert elapsed <= 150 and 'Interface OK' in log
        for g in groups:
            lim=next(line for line in doc.splitlines() if line.startswith('| '+g+' |')).split('|')[2:8]
            for key,limit in zip(names,lim):
                row=rows[g+'.'+key]
                assert row['ceiling']==float(limit) and 15<=row['headroom_pct']<=24, row
        values=[row['headroom_pct'] for row in rows.values()]
        print(run,min(values),max(values),elapsed,600/elapsed)
    trial=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-208-neurips-spera-sp-r0-a1-1798622619/bme-208-neurips-spera-spherical__HR7p8on'
    old=json.loads((trial/'verifier/results.json').read_text())
    assert reward('r0-recheck-r0_winner')==1
    assert data('r0-recheck-r0_winner')['summary']['pooled_scores']==old['summary']['pooled_scores']
    for mode in ['nop','standalone_bypass','r0_winner','strong_competent_baseline','decoupled_or_static']:
        run='dev-'+mode
        assert reward(run)==0
        if mode in ['nop','standalone_bypass']:
            assert data(run)['summary']['error']=='lead_field not implemented'
            continue
        assert data(run)['summary']['recordings_evaluated']==320
        assert all(c['passed'] for c in data(run)['cases'] if 'ceiling' not in c)
        missed=[sum(not scores(run)[g+'.'+key]['passed'] for key in names) for g in groups]
        print(mode,missed)
        assert all(missed)
if __name__=='__main__':
    check(sys.argv[1])
