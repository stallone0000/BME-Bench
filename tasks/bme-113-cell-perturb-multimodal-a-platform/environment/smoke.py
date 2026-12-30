"""A single small synthetic tile. Only the interface is exercised."""
import numpy as np
from processing import tile, registration, spot_decoding


def main():
    r = np.random.default_rng(72)
    z,y,x = np.indices((4,48,48))
    f = np.full((48,48),25.)
    for cy in [6,17,29,40]:
        for cx in [7,18,30,41]:
            f += r.uniform(150,300)*np.exp(-((y[0]-cy)**2+(x[0]-cx)**2)/3)
    fid = r.poisson(np.broadcast_to(f,(7,48,48))).astype('f')
    codes = np.eye(21,dtype='f')[[[0,4,9,12],[1,3,6,18],[2,7,14,16],[5,10,15,20]]].sum(1)
    signal = np.full((4,21,48,48),25.)
    for code,(cz,cy,cx) in zip(codes,[(1,15,21),(2,35,35),(1,30,10)]):
        image = 200*np.exp(-.5*(((z-cz)/.6)**2+((y-cy)**2+(x-cx)**2)/1.2**2))
        signal += image[:,None]*code[None,:,None,None]
    raw = r.poisson(signal).astype('f')+r.normal(0,2,signal.shape).astype('f')
    mask = 1+(x>24).astype('i')
    coarse = tile.initial(fid)
    residual = registration.imagestack_compute_registration(fid,coarse)
    flow = tile.geometry(fid,coarse,residual)
    stack = tile.apply_shifts_by_image_index(raw,flow)
    rows = spot_decoding.extract_spot_traces(stack,codes,3,np.array([.6,1.2,1.2]),
                                             np.ones(21),np.eye(3),2.,mask)
    for a in (rows,residual):
        assert isinstance(a,np.ndarray) and a.dtype.kind=='f'
    tile.export(rows,codes,3,mask)
    print("Tile interface OK")


if __name__ == '__main__':
    main()
