import sys,json
for name in sys.argv[1:]:
    stats=json.load(open(name+'.json'))
    print(name,stats['elapsed_sec'])
    for key,reg in stats['regimes'].items():
        print(key[:3],*(f'{v:7.4f}' for v in reg['mean'].values()))
    print('avg',*(f'{v:7.4f}' for v in stats['pooled_metrics'].values()))
    print('max',*(f'{v["value"]:7.4f}' for v in stats['max_regime_metrics'].values()))
