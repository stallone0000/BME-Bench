import numpy as np,json,sys
def read(name):
 s=open('checks/'+name+'.log').read()
 return json.JSONDecoder().raw_decode(s.split('reward=')[-1].split('\n',1)[1])[0]['cases']
for name in sys.argv[1:]:
 c=read(name)
 m=np.array([i['mean'] for i in c if 'mean' in i])
 h=np.array([i['integrity'] for i in c if 'integrity' in i])
 np.set_printoptions(precision=5,suppress=True)
 print(name,h.max(0),m[-1],m[:-1].max(0))
 print(m[:-1])
