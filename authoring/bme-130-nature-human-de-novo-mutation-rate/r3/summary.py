from readlog import *
def room(g): return 100*(1-g['value']/g['limit'])
for f in sorted(Path('logs').glob('*.log')):
    if 'reward ' not in f.read_text(): continue
    d=read(f.stem)
    g=d['gates']
    print(f.stem,d['counts'],d['wall'],d['reward'])
    if 'value' not in g[0]: continue
    print('pooled',*[round(x['value'],6) for x in g[-6:]])
    if f.stem.startswith(('dev','unseen')):
        print(min(map(room,g)),max(map(room,g)),[(x['family'],x['name'],room(x)) for x in g if not 15<=room(x)<=24])
