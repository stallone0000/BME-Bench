import sys,runpy,contextlib,io,json
from pathlib import Path
report=io.StringIO()
with contextlib.redirect_stdout(report):
    d=runpy.run_path('blind_report.py')
assert d['seconds']<=150 and min(d['margins'])>=15
assert d['errors']==d['nerrors']==0 and d['reward']==1 and d['nreward']==0
assert d['oracle']['counts']==dict(total=14,**{'pass':14,'fail':0})
for mode in ['nop','standalone-bypass','static','competent','winner','nan','crash','malformed']:
    path=d['controls']/mode
    assert float((path/'log').read_text().splitlines()[-2])==0
    data=json.loads((path/'results.json').read_text())
    assert data['counts']['fail']>=1
    if mode in ['competent','winner']:
        assert sum(not v for k,v in data['families'].items() if k!='pooled')>=2
author=d['author']
(author/'B-REPORT.md').write_text(report.getvalue())
status=dict(status='ready_for_c',task_id=d['task'],harbor_oracle_reward=d['reward'],harbor_nop_reward=d['nreward'],oracle_verify_sec=d['seconds'],total_hidden_cases=d['oracle']['counts']['total'],wrong_controls_failed=4,independent_oracle_verified=True)
(author/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
