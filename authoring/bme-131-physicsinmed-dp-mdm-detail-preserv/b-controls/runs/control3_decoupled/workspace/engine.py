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
    """Lockstep updates. Each proposal sees the same pre-update echo stack."""
    sens = scan['sens']
    count, h, w = scan['shot'].shape
    basis = grid((h, w))
    radius = np.linalg.norm(basis[..., 1:], axis=-1)/np.pi
    windows = [(.04+radius**2)**.35, radius >= .14, radius >= .36]
    sigmas = np.geomspace(.004, .08, LEVELS)
    tile = np.s_[h//2-4:h//2+5, w//2-4:w//2+5]
    shared = {}
    train = {key: np.copy(v) for key, v in scan.items()}
    for v in train.values():
        v.flags.writeable = False
    views, priors, receivers, images = [], [], [], []
    for e in range(count):
        view = {key: v[e] for key, v in train.items() if key not in ('sens','times')}
        view.update(sens=train['sens'], echo=e, train=train, shared=shared)
        views.append(view)
        receivers.append(Receiver(view, basis.copy()))
        priors.append(Prior(view))
        k = np.zeros_like(view['y'])
        k[tile] = project(view['y'][tile], (3,3), 18)
        images.append(decode(k, sens))
    params = np.empty((count, scan['nav'].shape[1], 3))
    for step, i in enumerate(reversed(range(LEVELS))):
        sigma = float(sigmas[i])
        adjacent = float(sigmas[i-1]) if i else 0.
        for stage, window in enumerate(windows):
            band = np.broadcast_to(window[...,None], k.shape).astype('f')
            for correct in (False, True):
                state = step, stage, correct
                frames = np.stack(images)
                frames.flags.writeable = False
                proposals = []
                for e, prior in enumerate(priors):
                    views[e]['frames'] = frames
                    k = encode(images[e], sens)
                    guess = prior.estimate(images[e].copy(), k.copy(), band[:,:,0].copy(),
                                           sigma, *state)
                    if np.shape(guess) != (h,w) or not np.isfinite(guess).all():
                        raise ValueError('invalid conditional image')
                    proposals.append(pc_mean(k, band, encode(guess,sens), sigma, adjacent, correct))
                spectra = np.stack(proposals)
                spectra.flags.writeable = False
                for e, receiver in enumerate(receivers):
                    views[e]['proposals'] = spectra
                    gen = proposals[e]
                    p, gain = receiver.update(gen.copy(), sigma, *state)
                    y, shot = scan['y'][e], scan['shot'][e]
                    if (np.shape(p) != params[e].shape or np.shape(gain) != y.shape
                        or not np.isrealobj(p) or not np.isrealobj(gain)
                        or not np.isfinite(p).all() or not np.isfinite(gain).all()
                        or np.any(p[0] != 0) or np.any(np.abs(p)>[1.5,2,2])
                        or gain.min()<0 or gain.max()>1):
                        raise ValueError('invalid readout correction')
                    params[e] = p
                    active = shot >= 0
                    angle = (basis[active]*p[shot[active]]).sum(1)
                    target = y[active]*np.exp(-1j*angle[:,None])
                    gen[active] += gain[active]*(target-gen[active])
                    images[e] = decode(gen, sens)
    return np.stack(images), params
