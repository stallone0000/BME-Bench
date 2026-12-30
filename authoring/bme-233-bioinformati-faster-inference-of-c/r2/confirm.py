from pathlib import Path
import json
p=Path('r2')
for k in ['r1_winner','first_order','standalone_bypass']:
    a,b=(json.loads((root/(k+'.json')).read_text()) for root in [p/'pre-repeat',p])
    assert a['cases'][:-1]==b['cases'][:-1] and a['counts']==b['counts']
    log=(p/(k+'.log')).read_text()
    assert 'reward=0.0' in log and 'unexpected EOF' not in log
    print(k, b['counts'],'matches pre-repeat non-resource results')
for k in ['first_order','strong_competent_baseline']:
    rows=[row['details'] for row in json.loads((p/(k+'.json')).read_text())['cases'] if row['family'].startswith('panel')]
    assert len(rows)==12
    for j,d in enumerate(rows):
        ratios=[a/b for a,b in zip(d['axis_scores'],d['ceiling'])]
        if k=='first_order':
            assert all(ratios[i]<1 for i in [0,1,3]) and all(ratios[i]>1 for i in [2,4])
        else:
            recorded=(p/'horizon.log').read_text().splitlines()[j]
            assert abs(float(recorded.split()[-1])-max(ratios))<1e-8
            assert float(recorded.split()[1])<1 and float(recorded.split()[2])>1
    print(k,'diagnostic confirmed')
