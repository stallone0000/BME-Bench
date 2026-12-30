import ast,json,sys
for file in sys.argv[1:]:
 rows=json.load(open(file))['cases'] if file.endswith('.json') else [ast.literal_eval(l) for l in open(file) if l.startswith('{')]
 print(file)
 for r in rows:
    print(r['index'], *(round(x*1e6) for x in r['rms'].values()))
 print('max',*(round(max(col)*1e6) for col in zip(*(r['rms'].values() for r in rows))))
