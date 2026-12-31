import torch, numpy as np
from core.encoder import Encoder
ck=torch.load('/input.pt',weights_only=True,map_location='cpu')
model=Encoder(**ck['encoder_kwargs'])
model.load_state_dict({k[8:]:v for k,v in ck['student_state_dict'].items() if k.startswith('encoder.') and 'session_embed' not in k})
with open('student.f32','wb') as f:
 for v in model.state_dict().values():
  v.detach().numpy().astype('<f4').tofile(f)
