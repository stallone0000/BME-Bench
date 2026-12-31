import numpy as np
def postprocess_relations(df):
    x = df[['r0','r1','r2','r3','r4']].values
    vote = np.eye(11)[x].sum(axis=1)[:,:10]
    df['processed_relation'] = np.where(df.audit<0,vote.argmax(1),df.audit)
    return df
