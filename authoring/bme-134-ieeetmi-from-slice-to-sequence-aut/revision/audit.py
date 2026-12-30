import sys
sys.path.insert(0,'/tests')
exec(open('/tests/grade.py').read().split('cases=[{')[0])
for name in profiles:
    for j in range(8):
        (frames,spacing,blur),g=volume(name,j)
        assert all(0<len(q)<=40 for _,_,q in frames)
        out=np.concatenate([np.column_stack((np.full(len(t),i+1),t)) for i,t in enumerate(g)])
        assert np.max(abs(score(g,out,spacing[0])[0]))<1e-10
        for wrong in [out[:1], np.vstack([out,out[:3]+[10,0,0,0,0,0]]),out*np.nan,out-[0,0,200,0,0,0]]:
            try: score(g,wrong,spacing[0])
            except ValueError: continue
            raise AssertionError()
print('96 exact truth checks and 384 invalid prediction checks passed')
