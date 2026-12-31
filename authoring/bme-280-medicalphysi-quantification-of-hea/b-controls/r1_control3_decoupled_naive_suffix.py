# Control 3: decoupled / static / naive partial implementation
# Ignores slice-dependent bending/twist, ignores eccentric rings, ignores yielding shell contact.
from scipy.ndimage import gaussian_filter


def recover(case):
    plan = case['plan']
    mask = case['mask']
    plastic = case['plastic']
    thick = float(case['thickness'])
    off = case['offset']
    hu = case['hu'][0]
    z, a = plan.shape

    ok = np.isfinite(hu[..., 0])
    # Naive global median shift (ignores bending/twist and correlated rotation)
    dx, dy = np.median(case['bone'][0], axis=0)
    theta = 2.0 * np.pi * np.arange(a) / a

    # Naive fixed-mask subtraction and -500 HU threshold crossing
    m_off = (mask - plan)[..., None]
    shell_box = ((off[None, None, :] >= m_off) & (off[None, None, :] < m_off + thick)).astype(float)
    clean = np.nan_to_num(hu, nan=-1000.0) - 1000.0 * plastic[..., None] * shell_box
    above = clean > -500.0
    idx = np.clip(np.sum(above, axis=-1) - 1, 0, len(off) - 1)
    edge = off[idx]
    rad_shift = dx * np.cos(theta)[None, :] + dy * np.sin(theta)[None, :]
    delta = np.where(ok, edge - rad_shift, 0.0)
    wt = gaussian_filter(ok.astype(float), sigma=(1.2, 1.2), mode=('reflect', 'wrap'))
    num = gaussian_filter(delta * ok, sigma=(1.2, 1.2), mode=('reflect', 'wrap'))
    out = plan + num / np.clip(wt, 0.05, None)
    return np.clip(out, 20.0, 120.0)[None, :, :]
