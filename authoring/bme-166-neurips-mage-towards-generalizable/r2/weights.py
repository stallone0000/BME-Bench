from instrument import Instrument
import torch
d=torch.load('/input/ckpts/mage.ckpt',map_location='cpu',weights_only=True)['state_dict']
ref={k:x for k,x in d.items() if k.startswith(('patch_embed.','encoder.','aggregator.'))}
actual=Instrument(800).state_dict()
assert actual.keys()==ref.keys()
for k,x in actual.items():
    assert x.dtype==ref[k].dtype and x.shape==ref[k].shape and x.numpy().tobytes()==ref[k].numpy().tobytes(), k
print(len(ref),sum(x.numel() for x in actual.values()),'bit-exact')
