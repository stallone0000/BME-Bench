"""Tiny shape check. There are no performance assertions here."""
import pandas as pd
from evidence import normalize
from pipeline import postprocess_relations

if __name__ == '__main__':
    rows = [(17,0,0,1,1,3,1,1,1),(17,0,1,-1,3,-1,0,1,3)]
    df = pd.DataFrame(rows, columns='PMCID batch section audit r0 r1 r2 r3 r4'.split())
    df['e1_text'], df['e2_text'] = 'oats','LDL cholesterol'
    df['e1_type'], df['e2_type'] = 'foodRelated','proteinEnzyme'
    df['e1_annotation_id'],df['e2_annotation_id'] = ['C3,A3','A3'],'C6'
    out = postprocess_relations(normalize(df))
    assert out.index.equals(df.index)
    y = out.processed_relation.to_numpy()
    assert y.shape==(2,) and y.dtype.kind in 'iu' and ((0<=y)&(y<10)).all()
    print('interface OK')
