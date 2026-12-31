from pathlib import Path
a=Path(__file__).resolve().parent
w=a/'a-controls/r0_winner/heads.py'
s=w.read_text().replace('_COUNT = _PROFILE + 1','''_FLOW = _PROFILE + 1
_GHOST = _FLOW + 4
_COUNT = _GHOST + 2''')
s=s.replace('def _initialize', '''def _calibrate(data, columns, y):
    """Estimate the polarity mismatch near DC, shared across slices."""
    center = data.shape[-2] // 2
    def column(k):
        return (data * (columns[..., None, :] == center + k)).sum(-1)

    # The even component of the adjacent pair roughly tracks the central
    # projection. Fit a circular regression, allowing an independent jump
    # on any frame and downweighting the background.
    product = ((column(-1) + column(1)) * column(0).conj()).sum(1, keepdim=True)
    u = y[:, 0] / 8
    weight = product.abs()
    mass = weight.sum(-1, keepdim=True).clamp_min(1.e-7)
    mean = (weight * u).sum(-1, keepdim=True) / mass
    centered = u - mean
    slope = ((product[..., 1:] * product[..., :-1].conj()).sum(-1, keepdim=True).angle() * 8)
    for _ in range(2):
        corrected = product * torch.exp(-1j * slope * centered)
        phase = corrected.sum(-1, keepdim=True).angle()
        error = (corrected * torch.exp(-1j * phase)).imag
        slope = slope + (error * centered).sum(-1, keepdim=True) / (
            weight * centered.square()).sum(-1, keepdim=True).clamp_min(.001)
    angle = (phase + slope * centered).unsqueeze(-1)
    return data * torch.exp(-1j * angle * columns[..., None, :].remainder(2))


def _initialize''')
s=s.replace('    image = unit * ((1 - ratio) * p + ratio * q)','''    # Muscle stays on the smooth background field. Blood has a distinct
    # inflow amplitude and a phase surface varying with the cardiac gate.
    flow_phase = (spatial[..., :3] * params[:, None, None, _FLOW+1:_GHOST]).sum(-1)
    blood = torch.polar(params[:, _FLOW, None, None].exp().expand_as(flow_phase), flow_phase)
    image = unit * ((blood - ratio) * p + ratio * q)''')
s=s.replace('unit * (1 - ratio)', 'unit * (blood - ratio)').replace('unit * ((1 - ratio)', 'unit * ((blood - ratio)')
s=s.replace('ratio * profile_slope[..., 1]))[..., None]), dim=-1)','''ratio * profile_slope[..., 1]))[..., None],
                     (unit * blood * p)[..., None],
                     (1j * unit * blood * p)[..., None] * spatial[..., :3]), dim=-1)''')
for old,new in [(' .45, 1.7]', ' .45, 1.7, 1., .06, .4, .4, .1, .1]'),
                ('8., 10.]','8., 10., .35, .09, .12, .12, 0., 0.]'),
                ('100., 200.]','100., 200., .25, .01, .15, .15, 0., 0.]'),
                ('16., 30.]','16., 30., 9., .65, 3., 3., 140., 120.]')]:
    assert old in s
    s=s.replace(old,new)
s=s.replace('    initial, cy, cx, noise2 =','    data = _calibrate(data, columns, y)\n    initial, cy, cx, noise2 =')
s=s.replace('expand(n, _COUNT, h, m)','expand(n, _GHOST, h, m)').replace('    for it in range(42):','''    odd = columns[:, None, :].remainder(2)
    polarity = torch.stack((odd.expand(n, h, m), odd * (y / 8)), 1)
    for it in range(36):''')
s=s.replace('        cross = (data * prediction.conj()).sum(-2)','''        # Refine the calibration against both tissues and both slices.
        drift = (params[:, _GHOST:, None, None] * polarity).sum(1)
        corrected = data * torch.exp(-1j * drift)
        cross = (corrected * prediction.conj()).sum(-2)''').replace('residual = data *','residual = corrected *')
s=s.replace('        del jac\n','''        del jac
        jac_measured = torch.cat((jac_measured, polarity * (1j * prediction[:, None])), 1)
''')
s=s.replace('        params[:, _PROFILE].clamp_(-.12, .70)','''        params[:, _PROFILE].clamp_(-.12, .70)
        params[:, _FLOW].clamp_(-.5, .5)
        params[:, _FLOW+1:_GHOST].clamp_(-1.85, 1.85)
        params[:, _GHOST:].clamp_(-.65, .65)''')
s=s.replace('split(20)','split(14)').replace('limit = noise * 3.0 + .07','limit = noise * 2.0 + .04').replace('clamp(.16, 1.)','clamp(.025, 1.)').replace('        if it < 10:\n            weight = weight.sqrt()', '''        if it < 10:
            weight = weight.sqrt()
        else:
            # A mistimed line need not differ by a constant phase.
            weight = weight.square()''')
(a.parents[1]/'tasks'/a.name/'solution/readout.py').write_text(s)
