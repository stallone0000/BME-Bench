from pathlib import Path
exec(Path('/tests/grade.py').read_text().split('tmp=Path(sys.argv')[0])
for r in range(12):
    for k in range(8):
        g,(p,_,d),b,frames=generate(r,k)
        assert len(g)==6 and len(frames)==36
        for z in range(18):
            assert 1<=len(frames[f'q{z}'])<=40
            assert frames[f'h{z}'].shape==(120,144)
        out=np.array([[j+1,z,*box] for j,t in g.items() for z,box in t.items()])
        assert all(3<=len(t)<=9 for t in g.values())
        assert max(map(max,score(g,validate(out),p,b)))<1e-12
        for bad in [out[:1],out*np.nan,out-500,np.vstack([out,out]),np.vstack([out,out+[10,0,0,0,0,0]]),out[[0,2]]]:
            try: validate(bad)
            except AssertionError: continue
            raise RuntimeError('malformed accepted')
print('96 self-scores and 576 malformed rejection checks passed')
