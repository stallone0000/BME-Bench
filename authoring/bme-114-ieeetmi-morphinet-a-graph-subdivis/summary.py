import json,sys,pathlib
def load(name):
    s=pathlib.Path('runs/'+name+'.log').read_text()
    return json.JSONDecoder().raw_decode(s[s.index('{'):])[0]
if __name__=='__main__':
    for name in sys.argv[1:]:
        obj=load(name)
        print(name,obj.get('error',''))
        rows=[list(c['metrics'].values()) for c in obj['cases'] if 'metrics' in c]
        if rows:
            for r in rows+[list(map(max,zip(*rows[:-1])))]:
                print(' '.join('%.6f'%x for x in r))
