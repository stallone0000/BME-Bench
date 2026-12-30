import sys,json
for f in sys.argv[1:]:
 print(f)
 for row in json.load(open(f))['cases']:
  if not row['index']:print('   ',' '.join(row['metrics']))
  print('%2d'%row['index'],' '.join('%.3f'%v for v in row['metrics'].values()),*row['errors'])
