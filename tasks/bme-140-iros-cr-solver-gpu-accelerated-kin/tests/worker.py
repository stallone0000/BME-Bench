"""Isolated candidate worker executed under python3 -I as an unprivileged user."""
import json
import os
import sys
import time
import traceback
import numpy as np

KEYS = ('start', 'goal', 'position', 'rotation', 'lag', 'gain', 'bias', 'centers', 'radii')


def main():
    pkg_parent, in_npz, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    sys.path.insert(0, pkg_parent)

    try:
        from arm.tdcr_robot import TDCRRobot
        from arm.traj_optimizer import TrajOptimizer
    except Exception:
        with open(os.path.join(out_dir, 'import_error.txt'), 'w') as f:
            f.write(traceback.format_exc())
        sys.exit(2)

    data = np.load(in_npz)
    count = int(data['count'][0])

    for i in range(count):
        meta = {'index': i, 'error': None, 'elapsed_sec': 0.0, 'dtypes': {}}
        case = {}
        for k in KEYS:
            arr = np.array(data[f'c{i}_{k}'], dtype=np.float64, copy=True)
            arr.flags.writeable = False
            case[k] = arr
        n = int(case['position'].shape[0])
        u_ramp = np.linspace(case['start'], case['goal'], n).astype(np.float64)
        u_ramp.flags.writeable = False
        u_zero = np.zeros((n, 4, 2), dtype=np.float64)
        u_zero.flags.writeable = False

        arrays = {}
        t0 = time.perf_counter()
        try:
            u = TrajOptimizer(case).optimize_tip_traj_follow()
            meta['elapsed_sec'] = float(time.perf_counter() - t0)
            if not isinstance(u, np.ndarray):
                raise TypeError(f'optimize_tip_traj_follow returned {type(u).__name__}, expected ndarray')
            meta['dtypes']['u'] = str(u.dtype)
            arrays['u'] = np.asarray(u)

            if u.shape == (n, 4, 2) and u.dtype == np.float64 and np.isfinite(u).all():
                u_ro = u.copy()
                u_ro.flags.writeable = False
                for tag, cmd in (('plan', u_ro), ('ramp', u_ramp), ('zero', u_zero)):
                    q = TDCRRobot.respond(cmd, case)
                    if not isinstance(q, np.ndarray):
                        raise TypeError(f'respond({tag}) returned {type(q).__name__}')
                    meta['dtypes'][f'q_{tag}'] = str(q.dtype)
                    arrays[f'q_{tag}'] = np.asarray(q)

                    l = TDCRRobot.calculate_tendon_lengths(cmd)
                    if not isinstance(l, np.ndarray):
                        raise TypeError(f'calculate_tendon_lengths({tag}) returned {type(l).__name__}')
                    meta['dtypes'][f'l_{tag}'] = str(l.dtype)
                    arrays[f'l_{tag}'] = np.asarray(l)

                    if q.shape == (3, n, 4, 2) and q.dtype == np.float64 and np.isfinite(q).all():
                        q_ro = q.copy()
                        q_ro.flags.writeable = False
                        tf = TDCRRobot.forward_kinematics(q_ro)
                        if not isinstance(tf, np.ndarray):
                            raise TypeError(f'forward_kinematics({tag}) returned {type(tf).__name__}')
                        meta['dtypes'][f't_{tag}'] = str(tf.dtype)
                        arrays[f't_{tag}'] = np.asarray(tf)
            else:
                # Still probe respond/lengths/fk on ramp and zero for diagnostics
                for tag, cmd in (('ramp', u_ramp), ('zero', u_zero)):
                    q = TDCRRobot.respond(cmd, case)
                    meta['dtypes'][f'q_{tag}'] = str(np.asarray(q).dtype)
                    arrays[f'q_{tag}'] = np.asarray(q)
                    l = TDCRRobot.calculate_tendon_lengths(cmd)
                    meta['dtypes'][f'l_{tag}'] = str(np.asarray(l).dtype)
                    arrays[f'l_{tag}'] = np.asarray(l)
                    if isinstance(q, np.ndarray) and q.shape == (3, n, 4, 2) and np.isfinite(q).all():
                        tf = TDCRRobot.forward_kinematics(q)
                        meta['dtypes'][f't_{tag}'] = str(np.asarray(tf).dtype)
                        arrays[f't_{tag}'] = np.asarray(tf)
        except Exception:
            meta['elapsed_sec'] = float(time.perf_counter() - t0)
            meta['error'] = traceback.format_exc()

        if arrays:
            np.savez(os.path.join(out_dir, f'case_{i:02d}.npz'), **arrays)
        with open(os.path.join(out_dir, f'meta_{i:02d}.json'), 'w') as f:
            json.dump(meta, f)


if __name__ == '__main__':
    main()
