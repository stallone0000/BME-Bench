"""One dry interface check on a quiet frame. No scoring."""
import torch
from receiver import Receiver
from device import load_device

if __name__ == '__main__':
    torch.manual_seed(0)
    net = load_device(Receiver)
    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.float64)
    taps = zeros(16, 7, 5)
    taps[:, :, 0] = torch.eye(16, 7, dtype=torch.float64)
    case = dict(taps=taps, raw=zeros(16,200), keep=torch.ones(16,10,dtype=torch.bool),
                blank=torch.zeros(16,10,dtype=torch.bool), pad=torch.zeros(16,dtype=torch.bool),
                sd=zeros(16,1)+.01, tau=zeros()+.0005, a=zeros(200,7),
                b=zeros(200,7), sigma=zeros(200,7)+.1, bank=torch.eye(8,20,dtype=torch.float64))
    case['link'] = net.telemetry(case['raw'], case).double()
    assert case['link'].shape == (16,10,8)
    try:
        out = net.recover(case)
    except NotImplementedError:
        print('Device loaded. Receiver extension pending.')
    else:
        assert out.shape == (200,7) and out.dtype == torch.float64
        assert out.device.type == 'cpu' and torch.isfinite(out).all()
        print('Interface OK')
