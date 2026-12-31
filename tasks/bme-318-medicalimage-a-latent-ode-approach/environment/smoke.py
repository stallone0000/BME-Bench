import numpy as np
from modules import dynamics, anatomy, MEAN, SCALE, decode, N
from modules import PosteriorEncoder

ed, fields = anatomy(np.ones(2))
bank = dynamics([70])[0]
times = np.arange(12)/12
xyz = decode(ed, fields, bank, MEAN, times)[:, :, :N]
case = dict(ed=ed, fields=fields, bank=bank, mean=MEAN, scale=SCALE,
            times=times, xyz=xyz, phase=np.full_like(xyz,np.nan),
            axes=np.tile(np.eye(3),(6,1,1)), period=np.full((6,3),4.), bpm=np.array(70.))
z, clocks = PosteriorEncoder()(case)
for x, shape in zip((z, clocks), ((2, 8, 3), (6, 2))):
    assert isinstance(x, np.ndarray) and x.shape == shape and np.isfinite(x).all()
print("interface OK")
