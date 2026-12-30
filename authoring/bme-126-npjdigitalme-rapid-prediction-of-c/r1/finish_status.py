from pathlib import Path
import json
import re
base = Path(__file__).resolve().parent
result = json.loads((base/'template.json').read_text())
result.update(status='ready_for_b',round=1,real_system_mechanisms=[
    'Sparse geometric projection and anisotropic first arrivals through the ventricular inference pipeline',
    'Six serial calibration beats with node-specific recovery memory and regional conductivity and gain',
    'Contaminated resting deflections, shared contact clocks and rerouted zero-sum acquisition bank timing',
    'Five-pulse constrained pacing, reservoir recharge, saturation and prefix feasibility',
    'Independent all-lead field and program verification with pooled and worst-heart limits'],
    strong_baseline_failed_regimes=4, strong_baseline_multi_axis_failed_regimes=2,
    strong_baseline_failed_hearts=12, original_winner_failed_hearts=40,
    image=(base/'image.txt').read_text().strip(),
    platform='linux/arm64', signed_off_by='A',
    primary_margin_percent=[17.11,22.29],
    repeat_results_equal=True,
    evidence='r1/verification.txt')
trials = {}
for name in ['devFinal','dev2','freshFinal','fresh2','blind','holdout2','unseen','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
    d = base/name
    score = float((d/'reward.txt').read_text())
    assert score == float(len(trials)<7)
    seconds = float(re.search(r'total_seconds ([\d.]+)',(d/'run.log').read_text())[1])
    trials[name]=dict(reward=score,seconds=seconds)
result['docker_trials']=trials
result['minimum_runtime_headroom']=round(600/max(v['seconds'] for v in trials.values() if v['reward']==1),2)
result['validation_note']='All draws passed. The 15–24% margin band applies to the two primary suites. Additional seed margins varied. See A-REPORT.md.'
result['frozen_holdout_margin_percent']=[6.49,27.80]
(base.parent/'A-STATUS.json').write_text(json.dumps(result,indent=2)+'\n')
