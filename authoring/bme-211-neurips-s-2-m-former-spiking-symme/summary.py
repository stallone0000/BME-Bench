import json,sys
for path in sys.argv[1:]:
    d=json.load(open(path))
    print(path, d["reward"],d["counts"], d["resource"])
    for k,row in d["regimes"].items():
        print(k.ljust(20),' '.join('%9.6f'%x for x in row["losses"].values()))
    print('pooled'.ljust(20),' '.join('%9.6f'%v['value'] for v in d['pooled'].values()))
