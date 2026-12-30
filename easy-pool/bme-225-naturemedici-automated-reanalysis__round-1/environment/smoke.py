from pipeline import run

site = dict(af=0.001, AC=1, AF=0.002, phase=None, confirmed='', dn=0.01,
            reads=[[0, 0], [0, 0], [0, 0]], bias=0.5, error=0.01,
            csq=[dict(gene_id='G', biotype='protein_coding', consequence='frameshift')])
sample = dict(chrom='1', gene='G', affected=False, sites=[dict(site, pos=p) for p in (123, 235)],
              fragments=[], molecules=[], orders=[], rounds=[dict(slots=1, green=True, ratings=[['Unknown', 0]] * 2)])
events, origin, scores, orders = run(sample)
assert isinstance(orders, list) and isinstance(events, list) and len(origin) == 2
assert all(len(v) == 2 for v in scores)
print('Interface OK')
