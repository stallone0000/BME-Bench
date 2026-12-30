def compress(doc):
    # Maximum marginal local graph in isolation.
    out=[]
    for x in doc['sentences']:
        s=Lattice(x)
        out.append(s.rows[s.emission.sum(1).argmax()])
    return [out]*K
