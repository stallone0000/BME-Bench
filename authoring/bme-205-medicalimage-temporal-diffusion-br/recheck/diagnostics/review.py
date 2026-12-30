import json,sys
for name in sys.argv[1:]:
    results=json.load(open('recheck/'+name+'.json'))
    scores=[r for r in results['cases'] if 'metrics' in r]
    print(name)
    for axis in scores[0]["metrics"]:
        top=sorted(scores,key=lambda r:r['metrics'][axis],reverse=True)[:6]
        print(axis, ' '.join(f"{r['id'][:3]}_{r['id'][-1]} {r['metrics'][axis]:.5f}" for r in top))
