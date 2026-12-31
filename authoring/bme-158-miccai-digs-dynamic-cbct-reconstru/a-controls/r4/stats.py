import json, sys, pathlib, statistics
keys='vol_rmse_e3 moving_dssim heldout_proj_nrmse_pct tracking_mm preview_peak5 jac_det_mae cli_elapsed_sec'.split()
for tag in sys.argv[1:]:
    print(tag)
    f=pathlib.Path("results")/tag/"console.log"
    if f.exists():
        data=[json.loads(s) for s in f.read_text().splitlines() if s.startswith('{"id"')]
    else:
        data=json.load(open(tag))["cases"][4:16]
    rows=[]
    for d in data:
        m=d["metrics"]
        row=[m.get(k,0) for k in keys]
        rows.append(row)
        print(d["id"][5:7], ' '.join('%7.4f'%x for x in row), d.get("error","")[:95])
    print('av', ' '.join('%7.4f'%statistics.mean(a) for a in zip(*rows)))
