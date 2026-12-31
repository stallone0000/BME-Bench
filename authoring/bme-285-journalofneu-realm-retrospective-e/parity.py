from core.encoder import Encoder
from models.encoder import REALMEncoder
import numpy as np
import torch

torch.set_num_threads(2)
ck = torch.load('/src/checkpoints/realm_makin.pt',weights_only=True,map_location='cpu')
ref = REALMEncoder(**ck['encoder_kwargs']).eval()
state={k[8:]:v for k,v in ck['student_state_dict'].items() if k.startswith('encoder.')}
ref.load_state_dict(state)
frozen=Encoder.load()
assert all(torch.equal(v,state[k]) for k,v in frozen.state_dict().items())
data=np.random.default_rng(47).normal(size=(1,500,96))
with torch.inference_mode():
 expected=ref(torch.tensor(data,dtype=torch.float32).transpose(1,2).unsqueeze(2))
 got=frozen.embed(data)
 assert np.array_equal(expected.numpy(),got)
 data[:,251:]*=-2
 altered=frozen.embed(data)
 assert np.array_equal(altered[:,:251],got[:,:251])
 assert not np.array_equal(altered[:,251:],got[:,251:])
 print('Identical tensors:',sum(x.numel() for x in frozen.state_dict().values()),'scalars')
 print('Identical 500-frame output, identical prefix through 250 after suffix perturbation')
