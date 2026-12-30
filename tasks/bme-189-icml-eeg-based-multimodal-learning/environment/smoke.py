"""One interface fixture. There is no hidden target in this check."""
import numpy as np
import torch
from nets.HMultimodalNet import HMultimodalNet


def tiny():
    x = np.arange(100)/100
    waves = np.sin(2*np.pi*np.array([[6,8,10],[1,2,3],[15,20,25]])[...,None]*x)
    return dict(waves=waves, curvature=np.ones(3), y=waves[:,0][None,None].repeat(2,1),
                gain=np.ones((1,2,3)),mask=np.full((1,2),7,dtype=np.int64),
                delay=np.full((4,3),50,dtype=np.int64),mix=np.tile(np.eye(3),(4,1,1)),
                cov=np.tile(np.eye(300),(4,1,1)),retain=np.full((4,8),1/8),
                contact=np.full((5,4,4),1/4),h0=np.full(4,1/4),p0=np.full(5,1/5),
                renew=(1-np.eye(5))/4,dwell=np.full((5,4),1/4),init=np.full((5,27),1/27),
                source=np.full((5,27,27),1/27))


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    data = tiny()
    model = HMultimodalNet(data['curvature'])
    bank = tuple(x.numpy() for x in model(data['waves']))
    assert [x.shape for x in bank]==[(729,2,2,3,3),(729,9),(729,5)]
    result = model.recover(data,bank)
    assert result.dtype==np.int64 and result.shape==(1,3,2)
    assert np.all((result>=0)&(result<27))
    print('interface ok')
