import sys,json,pathlib
def read(path):
    s=pathlib.Path(path).read_text()
    i=s.index('{\n  "counts":')
    d,j=json.JSONDecoder().raw_decode(s[i:])
    reward=float(s[i+j:].split()[0])
    regimes=[x for x in d['cases'] if x['name'].startswith('regime_')]
    return d,reward,regimes
if __name__ == '__main__':
    for p in sys.argv[1:]:
        d,r,c=read(p)
        print(p,r,d['counts'], d.get('elapsed_sec'),d.get('peak_rss_mib'))
        for x in c:
            print(x['name'][:9],x['pass'],[round(v,7) for v in x['details'].get('metrics',{}).values()],x['details'].get('error',''))
        print('avg / max',[(x['details'].get('mean'),x['details'].get('max_shift')) for x in d['cases'] if x['name'].startswith('mean_')])
