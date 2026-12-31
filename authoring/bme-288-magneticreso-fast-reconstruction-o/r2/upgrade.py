from pathlib import Path
import re
p=Path('tests/workloads.py')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
s=s.replace('PROBE_SEED = 799901','BASE = 28103490\nPROBE_SEED = BASE + 99991').replace('_REGIME_BASE_SEEDS[regime] + k','BASE + _REGIME_BASE_SEEDS[regime] + k').replace('default_rng(788888)','default_rng(BASE)')
s=s.replace('    G = np.exp','''    log_mag *= np.minimum(1., .40 / np.max(abs(log_mag), axis=1, keepdims=True))
    log_ph *= np.minimum(1., .87 / np.max(abs(log_ph), axis=1, keepdims=True))
    G = np.exp''').replace('.40 / np.max','.399 / np.max').replace('.87 / np.max','.869 / np.max')
s=s.replace('    for l in range(L):\n        p0', '''    # Transient field shift during navigator excitation only
    B = rng.uniform(-8,8,(L,1,1)) + rng.uniform(-14,14,(L,1,1))*x + rng.uniform(-14,14,(L,1,1))*y
    P = np.empty((L,N//2,N//2))
    for l in range(L):
        p0''').replace('        F_e = F[l, ::2, ::2]', '''        P[l] = P_l
        F_e = (F[l] + B[l])[::2, ::2]''').replace('# Calibrated navigator amplitude (keeps Field RMSE in ~18-24% headroom band)','# Navigator amplitude')
s=s.replace('    p_miss = 0.22 if regime == "Intermittent" else 0.10','''    delay = rng.uniform(.016,.021,L)
    p_miss = 0.17 if regime == "Intermittent" else 0.065''').replace('p_imp = 0.12','p_imp = 0.095')
s=s.replace('        sig = u_l[None, :, :] * G[l, :, None, None] * moving[l, :, ::2, ::2]','''        # Even phase encodes on echo zero, odd on echo one (demodulated).
        a = u_l * G[l,:,None,None] * moving[l,:,::2,::2]
        b = a * np.exp(-rng.uniform(6,17,X_e.shape)*delay[l] +
                       1j*(P[l]+2*np.pi*delay[l]*F[l,::2,::2]))
        h = N//4
        sig = np.concatenate([a[:,:h]+a[:,h:], b[:,:h]-b[:,h:]], axis=1)''')
s=s.replace('    L_cov = np.linalg.cholesky(cov)','''    L_cov = np.linalg.cholesky(cov)
    dwell = rng.uniform(.00015,.00026,L)
    beta = rng.uniform(.48,.74,L) * np.exp(1j*rng.uniform(-np.pi,np.pi,L))
    noise = np.empty((C,N,L),complex)''')
s=s.replace('        X_mod = X_f * np.exp(2j * math.pi * te * F[l].reshape(-1))\n        Y_sig = (mov_l * X_mod[None, :]) @ exp_y.T','''        exp_y *= np.exp(2j*np.pi*(te+dwell[l]*kx_line[:,None])*F[l].reshape(-1))
        Y_sig = (mov_l * X_f) @ exp_y.T''')
s=s.replace('        Y[:, :, l] = Y_sig + L_cov @ z','''        for i in range(1,N):
            z[:,i] = beta[l]*z[:,i-1] + np.sqrt(1-abs(beta[l])**2)*z[:,i]
        noise[:,:,l] = L_cov @ z
        Y[:, :, l] = Y_sig + noise[:,:,l]''').replace('        xy=xy,','        xy=xy, delay=delay, dwell=dwell, beta=beta,').replace('        X=X,','        X=X, P=P, B=B, noise=noise,')
p.write_text(s)
p=Path('tests/verify_suite.py')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
s=s.replace('Independent Role B hidden','Scanner acceptance').replace('LOCAL_NOISE_LIMIT = 4.0','LOCAL_NOISE_LIMIT = 1.1').replace('sqrt(v)<=4','sqrt(v)<=1.1')
s=s[:s.index('def _compute_local_noise_v')]+'''def _compute_local_noise_v(bank, cov, beta):
    # Evaluate the filter on independent AR innovations. Walking back
    # over the full readout also includes the stationary first sample.
    n, shots, c, j, _ = bank.shape
    b = np.zeros((n,shots,c,n,c),complex)
    for t in range(j):
        rows = np.arange(n)
        b[rows,:,:,np.clip(rows+t-2,0,n-1),:] += bank[:,:,:,t,:]
    for i in range(n-1,0,-1):
        b[:,:,:,i-1,:] += beta[None,:,None,None]*b[:,:,:,i,:]
    b[:,:,:,1:,:] *= np.sqrt(1-abs(beta)**2)[None,:,None,None,None]
    return np.sum(abs(b@np.linalg.cholesky(cov))**2,axis=(2,3,4))/c


'''+s[s.index('def _check_physical_bounds'):]
s=s.replace('field, bank, cov):','field, bank, cov, beta):').replace('_compute_local_noise_v(bank, cov)','_compute_local_noise_v(bank, cov, beta)').replace('field, bank, scan["cov"])','field, bank, scan["cov"], scan["beta"])')
s=s.replace('stderr=subprocess.PIPE','stderr=sys.stderr').replace('    img_err = float(np.linalg.norm(img_z - img_t) / np.linalg.norm(img_t))','    img_err = float(np.linalg.norm((img_z - img_t)[~M]) / np.linalg.norm(img_t))').replace('"Image"', '"Ghost"')
s=s[:s.index('                stderr_tail =')]+'''                shutdown_detail = f"rc={rc}"
'''+s[s.index('            except subprocess.TimeoutExpired:',s.index('                stderr_tail =')):]
p.write_text(s)
