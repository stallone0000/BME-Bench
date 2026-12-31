"""Small interface check, no retrieval accuracy test."""
import numpy as np
from graph import retrieve
from reranker import GraphReranker

if __name__ == '__main__':
    notes = []
    for i in range(4):
        sentences = [] if i < 2 else [
            dict(id=2*i+j, gene=g, text=f'{g} negative.', family=False,
                 planned=False, call='NEG') for j,g in enumerate(['BRCA1','BRCA2'])]
        notes.append(dict(day=0, tags=['field0-a'], purity=.5, depth=[3,0,2],
                          alt=[1,0,0], sentences=sentences))
    model = GraphReranker()
    case = retrieve(dict(notes=notes, panels=[['BRCA1','BRCA2']]), model)
    p, y = model.reconcile(case)
    assert np.shape(p) == (1,2,2) and np.shape(y) == (1,2,2)
    assert np.allclose(np.sum(p,axis=2),1) and np.allclose(np.sum(p,axis=1),1)
    assert np.asarray(y).dtype.kind in 'iu'
    print('Interface OK')
