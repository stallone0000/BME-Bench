import sys,json,math
def stats(f):
    s=open(f).read()
    data=json.loads(s[s.index('{'):])
    rows=[list(c['scores'].values()) for c in data['cases'] if 'scores' in c]
    return rows,[math.sqrt(sum(x*x for x in v)/len(v)) for v in zip(*rows)],list(map(max,zip(*rows)))
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(f)
        if '{' not in open(f).read():continue
        rows,pooled,worst=stats(f)
        for r in [pooled,worst]:print(' '.join('%.6f'%x for x in r))
        print([round(r[0],4) for r in rows])
