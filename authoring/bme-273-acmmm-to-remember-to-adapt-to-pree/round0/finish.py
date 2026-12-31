"""Rebuild the handoff only after both complete reruns and all controls pass."""
import json
import subprocess
import sys
from report import a, cap, controls, failures, main, margins, oracles, pool, read, task

if not __debug__:
    raise RuntimeError('Verification requires Python assertions')
subprocess.run([sys.executable, '-B', str(a/'audit.py')],check=True)
seed = json.loads((a/'seed_spec.json').read_text())
repo = (a/'upstream-repo').resolve()
head = subprocess.check_output(['git','-c',f'safe.directory={repo}','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert head == seed['head_sha']
for n in oracles:
    r = read(n)
    assert r['reward'] == 1 and r['counts']['pass'] == len(r['cases']) == 22, n
    assert all(c['passed'] for c in r['cases'])
    assert r['elapsed_sec'] <= 120 and r['container_peak_bytes'] <= 3*1024**3
    assert r['metrics']['memory_mib']['total_peak_mib'] <= 3072
    assert len(r['metrics']['regimes']) == 12
    assert all(v['n_pairs'] == 192 and not v['guard_failures'] for v in r['metrics']['regimes'].values())
    assert all(15 <= m <= 24 for m in margins(n)), (n,margins(n))

for suite,stem in [('dev','final-dev'),('prospective','prospective')]:
    checks = read(suite+'-check')
    assert set(checks) == set(read(stem+'1')['metrics']['regimes'])
    assert all(c['pairs']==192 and c['updates']>0 and c['max_norm']<=2
               and .2<=c['gain_min']<=c['gain_max']<=1.8 for c in checks.values())
    for key in ('pooled','regimes'):
        assert read(stem+'1')['metrics'][key] == read(stem+'2')['metrics'][key]

for control in controls:
    d=read('final-'+control)
    assert d['reward']==0 and d['counts']['total']==22
    assert d['families']['source_integrity']['pass']==2
    if control not in ('standalone_bypass','nop'):
        assert len(d['metrics']['regimes'])==12 and len(d['metrics']['pooled'])==5
        assert all(v['n_pairs']==192 for v in d['metrics']['regimes'].values())
        assert d['families']['anti_bypass_and_determinism']['pass']==2
strong=failures('final-strong_competent_baseline')
assert sum(len(v)>=2 for v in strong.values())>=4
main()
def headroom(n):
    return {k:round(m,4) for k,m in zip([*('pooled_'+k for k in pool), *('worst_'+k for k in cap)],
                                          margins(n),strict=True)}
status = dict(status='ready_for_b', task_id=a.name, subdomain=seed['subdomain'], stack=seed['stack'],
              gpu_required=False, repo_url=seed['repo_url'], commit_sha=head,
              real_system_mechanisms=[
                  'Spatial RGB optical-density demixing with recurring camera setups',
                  'Source-free calibration and blind exposure transfer',
                  'Temporal and spectral uncertainty with grouped Fisher protection',
                  'Gradient conflict rejection on spatial crops and moving teacher',
                  'Measured pulse gain, optical interference, detector noise and Hann spectrum'],
              wrong_controls_failed=len(controls), strong_baseline_failed_regimes=sum(bool(v) for v in strong.values()),
              strong_baseline_regimes_over_multiple_caps=sum(len(v)>=2 for v in strong.values()),
              docker_oracle_rewards={n:read(n)['reward'] for n in oracles},
              cases_per_run=22, pairs_per_run=2304, gain_guard_violations=0,
              deterministic_repeats=True, unseen_seed_only_resampling=True,
              peak_verifier_seconds=max(read(n)['elapsed_sec'] for n in oracles),
              peak_combined_rss_mib=max(read(n)['metrics']['memory_mib']['total_peak_mib'] for n in oracles),
              headroom_percent={'dev':headroom('final-dev1'),'unseen':headroom('prospective1')},
              fresh_stress_headroom_percent=[round(f(margins('prospective1')),4) for f in (min,max)])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
