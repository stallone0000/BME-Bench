"""Independent receipt audit. Recompute all margins from unrounded per-scan measurements."""
from pathlib import Path
import json,sys,hashlib
w=Path(__file__).resolve().parent
limits=json.loads((w/'limits.json').read_text())
data={}
for name in sys.argv[1:]:
    folder=w/name
    logs=folder/'logs/verifier'
    res=json.loads((logs/'results.json').read_text())
    assert float((logs/'reward.txt').read_text())==res['reward']
    scans=[c for c in res['cases'] if c['id'].startswith('scan_')]
    assert len(scans)==12 and res['counts']['total']==19
    pooled,rep,mem=res['cases'][-3:]
    assert pooled['family']=='pooled_dual_lock'
    phys={k:[c['metrics'][k] for c in scans if k in c['metrics']] for k in limits}
    means={k:sum(v)/len(v) for k,v in phys.items() if len(v)==12}
    worst={k:max(v) for k,v in phys.items() if len(v)==12}
    def cap(i, k):
        if scans[i]['metrics'].get('short_arc'):
            if k=='tracking_mm': return 0.94
            if k=='jac_det_mae': return 0.0148
            if k=='preview_peak5': return 0.015
        if scans[i]['metrics'].get('half_fan'):
            return {'tracking_mm':1.48,'jac_det_mae':.029,'heldout_proj_nrmse_pct':1.42}.get(k,limits[k][1])
        return limits[k][1]
    margin={k:[100*(1-means[k]/limits[k][0]),100*(1-max(v/cap(i,k) for i,v in enumerate(phys[k])))] for k in means}
    m=pooled.get('metrics',{})
    for k in means:
        assert abs(means[k]-m['pooled_means'][k])<1e-10
        if len(means)==6:
            assert abs(margin[k][0]-m['pooled_margins_pct'][k])<1e-6
            assert abs(margin[k][1]-m['worst_scan_margins_pct'][k])<1e-6
    bad=[c for c in scans if not c['passed']]
    failed_axes={k:sum(v>cap(i,k) for i,v in enumerate(vals)) if len(vals)==12 else None for k,vals in phys.items()}
    print(name,res['reward'],res['counts'],len(bad),round(res['elapsed_sec'],2),failed_axes)
    if name.startswith('oracle/'):
        for k in margin: print(k,*(round(v,3) for v in margin[k]))
    data[name]=dict(reward=res['reward'],counts=res['counts'],seconds=res['elapsed_sec'],
        runtime_factor=1800/res['elapsed_sec'],means=means,worst=worst,margin_pct=margin,
        failed_scans=len(bad),failed_families=len({c['family'] for c in bad}),
        failures_by_metric=failed_axes,repeat=rep.get('metrics',{}),resources=mem['metrics'],
        result_sha256=hashlib.sha256((logs/'results.json').read_bytes()).hexdigest())
(w/'metrics.json').write_text(json.dumps(data,indent=2)+'\n')
