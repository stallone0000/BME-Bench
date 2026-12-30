import json,sys
import numpy as np
for f in sys.argv[1:]:
 s=open(f).read()
 j=json.JSONDecoder().raw_decode(s[s.index('{'):])[0]
 print(f,j['counts'])
 c=j['cases']
 if len(c)<140: print(c);continue
 m=np.array([x['value'] for x in c if 'value' in x]).reshape(13,6)
 print(np.round(m,5))
 print('max',m[:-1].max(0),np.max([x['integrity'] for x in c if 'integrity' in x],0))
