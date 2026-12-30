from run_eval import *
import panel
model=panel.frozen()
with np.load(PANEL_DIR/'panel.npz') as atlas:
 ref,prog=atlas['reference'],atlas['programs']
for idx in [6,7]:
 d=simulate_cohort(REGIMES[3],51529728+4*101+idx*17,ref.astype(float),prog.astype(float))
 props=model.intervene(**{k:v for k,v in d.items() if k not in ('lin','mode','Y')},reference=ref,programs=prog)
 for method,value,p in props:
  z=panel.readout(model,panel.encode_panel(model,ref))[0].numpy()
  z=z/np.linalg.norm(z,axis=1,keepdims=True)
  print(idx,method,value,score_cohort_exact(panel,model,z,p,np.zeros((len(p),4,24)),d['Y'],d['lin'],d['block'],d['mode'])[2],flush=True)
