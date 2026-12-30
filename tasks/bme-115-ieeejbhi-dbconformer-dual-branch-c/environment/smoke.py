from pathlib import Path

import numpy as np
import torch

from alignment import Stream
from decoder import Monitor


def main():
    torch.manual_seed(1)
    t = np.arange(1024)/256
    p = (np.arange(1024)%512 < 128)*2.8*np.sin(2*np.pi*64*t)
    basis = np.maximum(0,1-abs(2*t-np.arange(9)[:,None]))
    packet = dict(y=np.tile(p, (20, 1)), valid=np.ones((20, 1024), bool),
                  modes=np.eye(20, 8), pilot=p, aux=np.zeros((2, 1024)),
                  basis=basis, sigma=np.ones((20, 1)))
    x, gain, z = Stream().step(packet)
    assert all(a.shape == (20, 1024) and a.dtype == np.float64 for a in (x, gain, z))
    model = Monitor().load_calibration(Path(__file__).with_name('calibration.bin'))
    with torch.inference_mode():
        outputs = model(torch.from_numpy(z).float()[None, None])
    print("forward shapes", [tuple(o.shape) for o in outputs])
    if len(outputs) == 2:
        print("starter output only, telemetry incomplete")
    else:
        assert [tuple(o.shape) for o in outputs] == [(1,8,40), (1,20), (1,2)]
        print("interface OK")


if __name__ == '__main__':
    main()
