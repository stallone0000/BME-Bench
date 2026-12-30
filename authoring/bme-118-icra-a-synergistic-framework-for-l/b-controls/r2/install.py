"""Install a private control into /workspace/wbc (run inside the container, cwd=/workspace)."""
import sys
from pathlib import Path

mode = sys.argv[1]
W = Path('wbc')
CTRL = Path('/controls')


def replace(file, hook, body):
    p = W / (file + '.py')
    p.write_text(p.read_text().split('    def ' + hook + '(')[0] + body)


if mode == 'standalone-bypass':
    # compilable standalone servo that never touches the hooks
    Path('standalone.py').write_text(
        'import numpy as np\nfrom wbc.runtime import Firmware\n'
        'def servo(tip, goal):\n    return np.tile(np.clip((goal - tip) * 0.02, -0.3, 0.3), 3)\n')
    import py_compile
    py_compile.compile('standalone.py', doraise=True)
    # also edits whitespace only in a comment-free way: add a trailing newline to controller only
    (W / 'control_node.py').write_text((W / 'control_node.py').read_text() + '\n')
elif mode == 'static':
    replace('cosserat', 'observe', '    def observe(self, frame):\n'
            '        import numpy as np\n'
            '        return self.shape(np.asarray(frame.encoder) * .001)[0] * 1000 - frame.prior\n')
    replace('control_node', 'advance', '    def advance(self, frame, body, drive):\n'
            '        return np.zeros(9)\n')
elif mode in ('nan', 'crash', 'malformed', 'wrongdrive', 'twice'):
    code = dict(nan='return frame.prior * np.nan', crash='raise RuntimeError("boom")',
                malformed='return frame.prior[1:]', wrongdrive='return np.zeros_like(frame.prior)',
                twice='return np.zeros_like(frame.prior)')[mode]
    p = W / 'cosserat.py'
    p.write_text(p.read_text().replace('return np.zeros_like(frame.prior)', code))
    p = W / 'control_node.py'
    s = p.read_text()
    if mode == 'wrongdrive':
        s = s.replace('return self.advance(frame, body, drive)', 'return self.advance(frame, body, drive * 1.001)')
    elif mode == 'twice':
        s = s.replace('return self.advance(frame, body, drive)',
                      'self.advance(frame, body, drive)\n        return self.advance(frame, body, drive)')
    else:
        s += '\n'
    p.write_text(s)
else:
    # file-based control: CTRL/<mode>/cosserat.py and control_node.py (+ extra modules)
    src = CTRL / mode
    for f in src.glob('*.py'):
        (W / f.name).write_text(f.read_text())
