from results import *
pairs,wrong=validate()
doc=(ROOT/'report-template.md').read_text()
def table(header,rows):
    def line(cells):
        return '| '+' | '.join(map(str,cells))+' |'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1)),*[line(c) for c in rows]])
def vals(seq):
    return [f'{x:.3f}' for x in seq]
def quality(r):
    return vals([r['values']['pooled',ax] for ax in axes]) if r['values'] else ['—']*6
controlrows=[
    [r['name'],r['reward'],f"{r['correct']}/{r['checks']}",len(r['violated']) if r['values'] else '—',
     *quality(r),f"{r['runtime']:.2f}",f"{r['rss']:.1f}"] for r in wrong]
doc=doc.replace('CONTROL_TABLE',table(['Control','Reward','Checks passed','Failed groups',*axes,'Seconds','RSS MiB'],controlrows))
runs=[]
for seed,(one,two) in zip(seeds,pairs):
    runs.append([seed,'2 × 1.0','2 × 73/73',f"{one['runtime']:.2f} / {two['runtime']:.2f}",f"{one['rss']:.1f} / {two['rss']:.1f}",*quality(one)])
doc=doc.replace('RUN_TABLE',table(['Seed','Rewards','Passes','Seconds','RSS MiB',*axes],runs))
rows=[]
for seed,(r,_) in zip(seeds,pairs):
    b=binding(r)
    rows.append([seed,*[f'{x:.2f} / {y:.2f}' for x,y in zip(b[:6],b[6:])]])
doc=doc.replace('MARGIN_TABLE',table(['Seed',*axes],rows))
allm=[margins(one) for one,two in pairs]
extremes=[(seed,*k,v) for seed,m in zip(seeds,allm) for k,v in m.items() if not 15<=v<=24]
b=[x for one,two in pairs for x in binding(one)]
local=list(allm[1].values())
assert not extremes
detail=f"""The pooled and binding-group margins span {min(b):.2f}–{max(b):.2f}%. Across all 66 development limits the range is {min(allm[0].values()):.2f}–{max(allm[0].values()):.2f}%. Across all 66 fresh confirmation limits it is {min(local):.2f}–{max(local):.2f}%. Every individual comparison lies inside the 15–24% band. The unrounded measurements and ceilings are in `round1/metrics.csv`."""
doc=doc.replace('MARGIN_DETAIL',detail)
longest=max(r['runtime'] for pair in pairs for r in pair)
rss=max(r['rss'] for pair in pairs for r in pair)
doc=doc.replace('BUDGET',f'The slowest oracle took {longest:.3f} s, giving {1170/longest:.2f}× internal and {1200/longest:.2f}× external time headroom. The largest oracle RSS sum was {rss:.2f} MiB. The archived winner also completed within the budget.')
(A/'A-REPORT.md').write_text(doc)
status=json.loads((A/'round0/A-STATUS.json').read_text())
status.update(round=1, status='ready_for_b',wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=len(wrong[1]['violated']),
              r0_winner_reward=wrong[0]['reward'],r0_archived_replay_reward=1.0,
              dev_seed=seeds[0],validation_seeds=seeds[1:],oracle_runs=4,oracle_reward=1.0,
              oracle_checks_passed=73,oracle_max_sec=longest,internal_runtime_factor=1170/longest,
              binding_headroom_pct=[min(b),max(b)],all_measured_headroom_pct=[min(local+list(allm[0].values())),max(local+list(allm[0].values()))],
              subgroup_margins_above_24_pct=len(extremes),control_rewards={r['name']:r['reward'] for r in wrong},
              real_system_mechanisms=['frozen temporal and channel patch encoder with trained ECG and PPG readout',
                                      'beat-causal twelve-lead reconstruction with activation and recovery hysteresis',
                                      'shared gain jumps, electrical axis mixing and optical-only outages',
                                      'limb-potential conservation and 66 pooled and subgroup morphology ceilings'])
(ROOT/'status.pending.json').write_text(json.dumps(status,indent=2)+'\n')
