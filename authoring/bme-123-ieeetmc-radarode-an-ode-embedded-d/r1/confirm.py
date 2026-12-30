import json, pathlib, sys, math, statistics
root=pathlib.Path(__file__).resolve().parent
names=['recovery','alternans','reflection','reposition']
axes=['R','RR','T','wave','cycle','peak']

def receipt(folder):
    path=root/folder
    doc=json.loads((path/'results.json').read_text())
    cases=doc['cases']
    assert len(cases)==doc['counts']['total']==191
    assert doc['counts']['pass']==sum(c['passed'] for c in cases)
    assert doc['counts']['fail']==191-doc['counts']['pass']
    assert set(doc['families'])==set(names+['integrity','pooled'])
    assert doc['families']['integrity']
    assert len({(c['family'],c['name']) for c in cases})==191
    assert float((path/'reward.txt').read_text())==float(all(c['passed'] for c in cases))
    for name in doc['families']:
        assert doc['families'][name]==all(c['passed'] for c in cases if c['family']==name)
    scores={}
    for name in names+['pooled']:
        records=[c for c in cases if 'metrics' in c and (name=='pooled' or c['family']==name)]
        assert len(records)==(160 if name=='pooled' else 40)
        valid=[c for c in records if c['metrics'] is not None]
        if name!='pooled':
            assert set(c['name'] for c in records)==set(map(str,range(40)))
        for i,axis in enumerate(axes):
            agg,=[c for c in cases if c['family']==name and c['name']==axis]
            if len(valid)<len(records):
                assert agg['value'] is None and not agg['passed'] and agg['valid_records']==len(valid)
            else:
                mean=statistics.mean(c['metrics'][i] for c in valid)
                assert math.isclose(mean,agg['value'],rel_tol=1e-12)
                assert agg['passed']==(mean<=agg['limit'])
            scores[name,axis]=agg
    return doc,scores

if __name__=='__main__':
    for f in sys.argv[1:]:
        doc,scores=receipt(f)
        print(f,doc['counts'],doc['families'])
        if doc['counts']['pass']==191:
            margins=[100*(1-c['value']/c['limit']) for c in scores.values()]
            print(min(margins),max(margins))
            for key,c in scores.items():
                margin=100*(1-c['value']/c['limit'])
                if margin<15 or margin>24:print(key,margin)
