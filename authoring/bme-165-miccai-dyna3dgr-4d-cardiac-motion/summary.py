import json,sys,glob
for path in sorted(glob.glob('runs/*/results.json')):
    r=json.load(open(path))
    if 'cases' not in r: continue
    print(path,r['passed'],r['seconds'])
    mx=list(map(max,zip(*[x["metrics"] for x in r['cases']])))
    for y,ceil in [(r["mean"],[.1065,.00745,.00690,.00183,.640]),(mx,[.140,.0091,.00955,.00225,.795])]:
        print([round(z,7) for z in y], [round(100*(1-z/w),2) for z,w in zip(y,ceil)])
    print('miss',*[len(x['miss']) for x in r['cases']], 'jac', min(x["jmin"] for x in r["cases"]),max(x["jmax"] for x in r["cases"]), 'err',max(x["err"] for x in r["cases"]))
