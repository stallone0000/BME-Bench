"""Tiny, noise-free interface check. Run with --solve to exercise both methods."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from DataPath import DataPath
from hsi import tivita_wavelengths
from run_parameter_images import ParameterImages


def smoke(d):
    h,w = 12,8
    z = (tivita_wavelengths()-500)/500
    basis = np.stack([np.ones(100),1-z,np.exp(-((z-.2)/.12)**2),
                      np.exp(-((z-.4)/.11)**2),np.exp(-((z-.9)/.2)**2)],1)
    p = np.full((h,w,5),.25)
    p[...,0] += (np.arange(h)%6)[:,None]*.01
    y,x = np.mgrid[:h,:w]
    dark = np.full((h,100),16.)
    white = np.full((h,w,100),740.)
    raw = np.rint(dark[:,None]+white*np.exp(-p@basis.T))
    for name,v,fmt in [('scan.dat',raw[::-1].swapaxes(0,1),'>f4'),
                       ('white.dat',white[::-1].swapaxes(0,1),'>f4'),
                       ('dark.dpic',dark,'>f8')]:
        with (d/name).open('wb') as f:
            np.array(v.shape,dtype='>i4').tofile(f)
            v.astype(fmt).tofile(f)
    psf = np.zeros((w,5,100))
    psf[:,2] = 1
    np.savez(d/'optics.npz',basis=basis,modes=basis,psf=psf,
             mask=(y[:6]-3)**2+(x[:6]-4)**2<=4,witness=np.ones((3,w,100)),
             back_psf=psf, times=np.stack([np.full(w,.2), np.full(w,.8)]),
             track=np.zeros(w),track_sd=np.array(.3),retention=np.zeros(100),
             power=np.array(1.),offset=np.zeros((2,w)),filter=basis[:,2]-basis[:,3],
             strain=np.zeros(w),strain_sd=np.array(.3),pilot=np.zeros(w),pilot_sd=np.array(.01),
             glow=np.zeros(100),lag=np.array(.8),survival=np.array(.5),
             turn=np.array(.1), sd=np.ones(100),ref=np.array(.01))
    path = DataPath(d)
    assert np.array_equal(raw,path.raw)
    if '--solve' in sys.argv:
        gain,coeff = ParameterImages([path]).compute(0)
        for v,shape in [(gain,(w,100)),(coeff,(h,w,5))]:
            assert v.shape == shape and v.dtype.kind == 'f' and np.isfinite(v).all()
    print('Interface OK')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        smoke(Path(folder))
