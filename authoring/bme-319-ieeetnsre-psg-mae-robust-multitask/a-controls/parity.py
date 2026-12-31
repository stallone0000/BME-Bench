"""Private check of loss reductions, bank support and patch ordering."""
import torch
from model.masks import generate_masks
from model.losses import loss_cont, sim_loss
from model.PSG_Decoder import PSG_Decoder, synthesis
from model.PSG_Encoder import PSG_Encoder

torch.manual_seed(98351)
masks = torch.stack([torch.stack(generate_masks(5,3000)) for _ in range(4)])
assert (masks.sum(1)==1).all()
x = masks*torch.randn(4,1,5,3000)
a,b = x.unbind(1)
hinge = loss_cont(a,b,detail=True)
torch.testing.assert_close(hinge.mean(),loss_cont(a,b))
torch.testing.assert_close(sim_loss(a,a),torch.tensor(0.),atol=1e-5,rtol=0)
assert hinge.shape==(4,10,9)
with torch.no_grad():
    code = PSG_Encoder().eval()(x.flatten(0,1), masks.flatten(0,1), torch.zeros(8,3000))
    y = PSG_Decoder().eval()(code)
    s = synthesis()
    target = (x.reshape(-1,300) @ s @ s.T).reshape_as(y)
    torch.testing.assert_close(y,target,atol=1e-5,rtol=1e-5)
print('Mask, contrast reduction and decoder layout verified')
