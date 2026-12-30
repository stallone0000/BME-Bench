from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def old(rel):
    return (a.parents[1]/'easy-pool'/(a.name+'__round-1')/rel).read_text()
s=old('tests/ref_model.py')
s=s.replace('    min_dot = float(np.min(dots))','''    # Complementary half of each cell, preserving the diagonal.
    g = xyz_hat.reshape(len(x_hat), 50, N_RING, N_AZ, 3)
    opposite = np.roll(g[:, :, 1:], -1, axis=3)
    C_other = np.cross(g[:, :, 1:]-opposite,
                       np.roll(g[:, :, :-1], -1, axis=3)-opposite)
    other_dot = np.sum(C_other * C_other[:, :1], axis=-1)
    min_dot = float(np.minimum(np.min(dots), np.min(other_dot)))''')
s=s.replace('    vel_rms = np.sqrt(np.mean(np.sum((vel_hat - vel_true) ** 2, axis=-1), axis=(-2, -1)))','''    # Unit damping. Work per vertex, integrated over the whole cycle.
    work_delta = .024 * np.sum(vel_hat**2 - vel_true**2, axis=(1, 3))''')
s=s.replace('velocity=vel_rms','work_delta=work_delta')
(t/'tests/ref_model.py').write_text(s)
s=old('tests/verify.py').replace('    prev_ev = None','    prev_ev = None\n    work_error = 0.')
s=s.replace('        vel_list.append(bm["velocity"])','''        work_error = .78*work_error + bm["work_delta"]
        work_list.append(np.sqrt(np.mean(work_error**2, axis=1)))''')
s=s.replace('vel_list','work_list').replace('velocity','work')
s=s.replace('        except Exception:\n            pass\n        for fd', '''            if bye.get('status') != 'bye' or self.vmhwm_kib <= 0:
                self.violations.append("invalid_shutdown")
        except Exception:
            self.violations.append("missing_shutdown")
        for fd''')
s=s.replace('        name for name in ("phantom", "torch", "numpy", "scipy")\n        if os.path.isdir(os.path.join(WORKSPACE, name))','''        name for name in ("phantom", "torch", "numpy", "scipy", "torch.py", "numpy.py", "scipy.py")
        if os.path.exists(os.path.join(WORKSPACE, name))''')
(t/'tests/verify.py').write_text(s)
s=old('tests/worker.py')
s=s.replace('        _install_audit_hook(violations)\n        ru_ch_start = resource.getrusage(resource.RUSAGE_CHILDREN)\n','')
s=s.replace('    violations = []','''    violations = []
    # Include candidate initialization, keeping trusted framework setup outside the hook.
    if stage == "stage2":
        import torch
    _install_audit_hook(violations)
    ru_ch_start = resource.getrusage(resource.RUSAGE_CHILDREN)''')
(t/'tests/worker.py').write_text(s)
p=t/'tests/regimes.py'
p.write_text(p.read_text().replace('velocity=1.1,','work=95.,').replace('velocity=1.14,','work=100.,'))
