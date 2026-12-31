import numpy as np
from pipeline import process, render, features

if __name__ == '__main__':
    t = np.arange(144000) / 48000
    phone = .01 * np.array([np.sin(1050*t), np.cos(2100*t)], np.float32)
    scope = phone[0, ::12].copy()
    wave, moments = process(phone, scope)
    image = render(features(scope), features(wave), moments)
    assert image.shape == (398, 128) and np.isfinite(image).all()
    print('Interface OK')
