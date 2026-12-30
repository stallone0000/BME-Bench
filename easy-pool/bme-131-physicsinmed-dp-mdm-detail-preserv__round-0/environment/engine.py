# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for deterministic complex means and segmented acquisition.
import numpy as np
from physics import fft2c, ifft2c
from SAKE import Receiver, project
from sampling import Prior, pc_mean

LEVELS = 25


def grid(shape):
    h, w = shape
    y, x = np.mgrid[:h,:w]
    return np.stack([np.ones_like(x), -2*np.pi*(y-h//2)/h,
                     -2*np.pi*(x-w//2)/w], axis=-1)


def encode(image, sens):
    return fft2c(image[...,None]*sens)


def decode(k, sens):
    return np.sum(ifft2c(k)*sens.conj(), axis=2)


def reconstruct(scan):
    y, sens, shot = (scan[key] for key in ('y','sens','shot'))
    shape = shot.shape
    basis = grid(shape)
    radius = np.linalg.norm(basis[...,1:], axis=-1)/np.pi
    windows = [(.04+radius**2)**.35, radius >= .14, radius >= .36]
    sigmas = np.geomspace(.004, .08, LEVELS)
    # Reconstruction state belongs to the scanner, not the extensions.
    private = {key: np.copy(v) if isinstance(v,np.ndarray) else v for key,v in scan.items()}
    for v in private.values():
        if isinstance(v,np.ndarray):
            v.flags.writeable = False
    receiver = Receiver(private, basis.copy())
    prior = Prior(private)
    r, c = np.where(shot == 0)
    tile = np.s_[r.min():r.max()+1, c.min():c.max()+1]
    k = np.zeros_like(y)
    k[tile] = project(y[tile], (3,3), 18)
    image = decode(k, sens)
    active = shot >= 0
    for step, i in enumerate(reversed(range(LEVELS))):
        sigma = float(sigmas[i])
        adjacent = float(sigmas[i-1]) if i else 0.
        for stage, window in enumerate(windows):
            band = np.broadcast_to(window[...,None], y.shape).astype('f')
            for correct in (False, True):
                k = encode(image, sens)
                state = step, stage, correct
                guess = prior.estimate(image.copy(), k.copy(), band[:,:,0].copy(),
                                       sigma, *state)
                if np.shape(guess) != shape or not np.isfinite(guess).all():
                    raise ValueError('invalid conditional image')
                gen = pc_mean(k, band, encode(guess,sens), sigma, adjacent, correct)
                p, gain = receiver.update(gen.copy(), sigma, *state)
                if (np.shape(p) != (len(scan['nav']),3) or np.shape(gain) != y.shape
                    or not np.isrealobj(p) or not np.isrealobj(gain)
                    or not np.isfinite(p).all() or not np.isfinite(gain).all()
                    or np.any(p[0] != 0) or np.any(np.abs(p)>[1.5,2,2])
                    or gain.min()<0 or gain.max()>1):
                    raise ValueError('invalid readout correction')
                angle = (basis[active]*p[shot[active]]).sum(1)
                target = y[active]*np.exp(-1j*angle[:,None])
                gen[active] += gain[active]*(target-gen[active])
                image = decode(gen, sens)
    return image, p
