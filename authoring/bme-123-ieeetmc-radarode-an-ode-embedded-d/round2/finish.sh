#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")/.."
sha256sum -c round2/freeze.sha256 >round2/final-check.log
python3 audit.py >>round2/final-check.log
python3 -B report2.py >round2/metrics.md
cat round2/intro.md round2/metrics.md round2/replay.md >A-REPORT.md
python3 -B - <<'PY'
from report2 import *
for suite in ['dev','fresh']:
    for i in (1,2):
        c,m,g,log,reward=read(f'{suite}-oracle-{i}')
        assert max(margins(m['pooled']))<=24
        assert min(margins(m['pooled']))>=15
        assert float(re.search('total_verifier_s ([.0-9]+)',log)[1])<=120
        assert int(re.search('cgroup_peak_bytes ([0-9]+)',log)[1])<3*1024**3
        assert 'Interface OK' in log
c,m,g,log,reward=read('dev-strong_competent_baseline-1')
assert len(m)==13 and all(all(x>b for x,b in row) for row in m.values())
p=a/'A-STATUS.json'
data=json.loads(p.read_text())
data.update(status='ready_for_b',wrong_controls_failed=4,strong_baseline_failed_regimes=len(m)-1)
data['real_system_mechanisms'][1]='coupled orientation, delayed reflection separation and electromechanical delay estimation'
p.write_text(json.dumps(data,indent=2)+'\n')
PY
