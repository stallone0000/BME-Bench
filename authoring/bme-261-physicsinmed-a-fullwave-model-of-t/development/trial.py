import sys,time,pathlib,numpy as np
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sys.path[:0]=[str(t/'tests'),str(t/'environment')]
import relaxation_parameters as rp
import phantom
exec((a/sys.argv[1]).read_text(),rp.__dict__)
start=time.monotonic()
errors=[]
for j in range(12):
 e=[]
 for i in range(int(sys.argv[2])):
  args,target=phantom.scan(rp.spectral_bank,int(sys.argv[3]),j,i)
  out=rp.reconstruct(*args)
  e.append(phantom.errors(out,target))
 errors.append(np.mean(e,axis=0))
 print(j,np.sqrt(errors[-1]).round(5),flush=True)
print('pool',np.sqrt(np.mean(errors,axis=0)),time.monotonic()-start)
