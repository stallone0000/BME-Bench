import torch, time, numpy as np
from models.encoder import REALMEncoder
torch.set_num_threads(2)
for name in ('realm_makin','teacher'):
 ck=torch.load('checkpoints/'+name+'.pt',map_location='cpu',weights_only=True)
 print(ck.keys(),ck['encoder_kwargs'])
 m=REALMEncoder(**dict(ck['encoder_kwargs'],max_sessions=200)).eval()
 s={k.removeprefix('encoder.'):v for k,v in ck.get('encoder_state_dict',ck.get('student_state_dict')).items() if (k.startswith('encoder.') or name=='teacher') and 'session_embed' not in k}
 print(m.load_state_dict(s,strict=False))
 with torch.no_grad():
  for n in (500,500,250,100):
   start=time.monotonic()
   y=m(torch.randn(1,96,1,n))
   print(name,n,time.monotonic()-start,y.std().item(),flush=True)
