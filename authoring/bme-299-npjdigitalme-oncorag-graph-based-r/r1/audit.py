"""Independent mechanical checks of score accounting and hard rejects."""
import numpy as np
from collections import Counter
import verify as v

rng=np.random.default_rng(342850)
graph,reranker,_ = v._load_orig_and_submitted()
bad=0
for spec in v.REGIME_SPECS:
    chart,I,G,C=v.generate_chart(rng,spec)
    case=graph.retrieve(chart,reranker.GraphReranker())
    assert set(case['qc'])=={'ladder','reference','bulk','length_bp','recovery'}
    def score(Y):
        assert v.validate_output((I,Y),case)[0]
        counts=Counter()
        v._accumulate(counts,case,I,G,C,I,Y)
        return counts
    perfect=score(G)
    assert all(not val for key,val in perfect.items() if key.endswith('_n'))
    all_y=np.full_like(G,-1)
    for b,panel in enumerate(case['panels']):
        for j,gene in enumerate(panel):
            for m in case['candidates'][gene]:
                if m['family'] or m['planned'] or m['call']=='NA':
                    y=np.full_like(G,-1)
                    y[b,0,j]=m['id']
                    assert not v.validate_output((I,y),case)[0]
                    bad+=1
                    continue
                s=int(np.argmax(I[b,:,m['row']]))
                all_y[b,s,j]=m['id']
                assert G[b,s,j] in (-1,m['id'])
                if G[b,s,j]!=-1:
                    assert C[b,s,j]==m['call']
    full=score(all_y)
    assert full['fa_n']==0 and full['un_n']==full['un_d']>0
    swapped=score(np.roll(all_y,1,axis=1))
    assert swapped['fa_n']==swapped['fa_d'] and swapped['un_n']==full['un_n']
    assert swapped['neg_n']==swapped['neg_d'] and swapped['find_n']==swapped['find_d']
    z=np.full_like(G,-1)
    b,s,j=np.argwhere(G>=0)[0]
    z[b,:,j]=G[b,s,j]
    y=np.full_like(G,-1)
    b,s,t=next((b,s,t) for b,s,t in np.ndindex(8,5,5) if s!=t and all_y[b,s,0]>=0 and all_y[b,t,1]>=0)
    y[b,s]=[all_y[b,s,0],all_y[b,t,1]]
    for out in [(I,z),(I,y),(I,G.astype(float)),(I*.98,G),(I*np.nan,G),(I[:-1],G),(I,np.full_like(G,-2))]:
        assert not v.validate_output(out,case)[0]
        bad+=1
print("Perfect, exhaustive and deranged release accounting verified across 12 regimes.")
print("Invalid outputs rejected",bad)
