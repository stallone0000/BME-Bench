from pathlib import Path
import os
s=Path('pilot190.sh').read_text()
s=s.replace('class FFD(nn.Module):','''# A process-local scratch stream retains no subject data. Reuse also bounds
# the number of vendor BLAS workspaces in a long-lived reconstruction worker.
_fit_stream = None

def fit_stream():
    global _fit_stream
    if _fit_stream is None:
        _fit_stream = torch.cuda.Stream()
    return _fit_stream


class FFD(nn.Module):''').replace('    stream = torch.cuda.Stream()', '    from cbct4d.ffd import fit_stream\n    stream = fit_stream()')
s=s.replace('    clock = tensor(temporal).requires_grad_()', '''    # Start with motion observable in many tracks. Give weak factors time
    # to separate from gantry parallax before letting them carry full weight.
    temporal *= np.sqrt(np.maximum(s[:3] / max(s[0], 1e-6), .05))
    clock = tensor(temporal).requires_grad_()
    active = tensor([1., 0., 0.])''').replace('basis @ clock) @ factors','basis @ (clock * active)) @ factors')
s=s.replace('range(240):','range(280):\n        if i == 42:\n            active.fill_(1.)').replace('125, 195','160, 234')
s=s.replace('0.03 * field.square()', '0.09 * field.square()')
Path(os.environ['t']+'/solution/solve.sh').write_text(s)
