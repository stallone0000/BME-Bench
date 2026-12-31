import sys, json, pathlib
def data(name):
    raw=pathlib.Path(name).read_text()
    return json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]
if __name__=='__main__':
    for name in sys.argv[1:]:
        if not pathlib.Path(name).stat().st_size:continue
        d=data(name)
        print(name,d['counts'],d['resources'])
        if not d['metrics']: print(d['cases'][-1])
        for row,metrics in d['metrics'].items():
            print(f"{row:10}", ' '.join(f"{m['value']:6.2f}" for m in metrics.values()))
