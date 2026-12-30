from grade import *
for r in range(12):
    for v in range(8):
        g,(frames,spacing,blur)=build(r,v)
        losses,counts=score(g,g,spacing[0])
        assert counts==[6,0,0] and max(map(max,losses))<1e-10
        assert len(frames)==18 and all(1<=len(f[2])<=40 for f in frames)
        for bad in (g[:1],np.vstack([g,g]),g*np.nan,g-1000,np.vstack([g,g+[10,0,0,0,0,0]])):
            try: tracks(bad)
            except AssertionError: continue
            raise RuntimeError('accepted malformed track')
print('96 perfect volumes, 480 malformed rejections')
