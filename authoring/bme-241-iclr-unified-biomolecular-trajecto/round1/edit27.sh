python3 - <<'PY'
from pathlib import Path
p=Path('recovery.py')
s=p.read_text().replace('        if d == 7:', '        if d >= 7:').replace('goal[1:, 3:] == goal[:-1, 3:]', 'goal[1:, 3:7] == goal[:-1, 3:7]').replace('goal[1:, 3:] != 0', 'goal[1:, 3:7] != 0').replace('i[3:], i[3:]', 'i[3:7], i[3:7]').replace('state[1:, 3:] - state[:-1, 3:]', 'state[1:, 3:7] - state[:-1, 3:7]').replace('rhs[1:, 3:] -= diff', 'rhs[1:, 3:7] -= diff').replace('rhs[:-1, 3:] += diff', 'rhs[:-1, 3:7] += diff')
a=s.index('    for iteration in range(17):')
b=s.index('        h, back =',a)
s=s[:a]+'''    translation_modes = np.eye(12).reshape(4, 3, 12)
    translation_modes -= translation_modes.mean(axis=0, keepdims=True)
    rotation_modes = np.eye(12).reshape(4, 3, 12)
    zeros = np.zeros_like(rotation_modes)
    for iteration in range(17):
        if iteration in (11, 14):
            _learn_pitch(bundle, state[:, :7], goal[:, 3:7], pose, observed, wr, pitch)
        if iteration == 15:
            state = np.pad(state, ((0, 0), (0, 24)))
            goal = np.pad(goal, ((0, 0), (0, 24)))
            prior = np.pad(prior, ((0, 0), (0, 24)))
            prior[:, 7:19] = 1 / 0.047**2
            prior[:, 19:] = 1 / 0.012**2
        center, orientation, linear, angular = bundle.shape(state[:, :7], pitch)
        if iteration >= 15:
            center += (translation_modes @ state[:, None, 7:19, None])[..., 0]
            orientation = _rotation(state[:, 19:].reshape(-1, 4, 3)) @ orientation
            linear = np.concatenate((linear, np.broadcast_to(
                np.concatenate((translation_modes, zeros), axis=-1), (f+1, 4, 3, 24))), axis=-1)
            angular = np.concatenate((angular, np.broadcast_to(
                np.concatenate((zeros, rotation_modes), axis=-1), (f+1, 4, 3, 24))), axis=-1)
'''+s[b:]
s=s.replace('    state[:, 3:] *= goal[:, 3:] != 0\n    center, orientation, _, _ = bundle.shape(state, pitch)',
'''    state[:, 3:7] *= goal[:, 3:7] != 0
    center, orientation, _, _ = bundle.shape(state[:, :7], pitch)
    center += (translation_modes @ state[:, None, 7:19, None])[..., 0]
    orientation = _rotation(state[:, 19:].reshape(-1, 4, 3)) @ orientation''')
p.write_text(s)
PY
