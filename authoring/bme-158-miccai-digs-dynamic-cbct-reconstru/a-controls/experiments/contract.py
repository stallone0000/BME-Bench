from pathlib import Path
p=Path("environment/CONTRACT.md")
s=(Path('../../easy-pool/bme-158-miccai-digs-dynamic-cbct-reconstru__round-1')/p).read_text()
s=s.replace('constant over time','canonical peak').replace(r'\rho_{n,t} = \rho_n.$$',r'''\rho_{n,t} = \frac{\rho_n}{\det \mathbf K(\boldsymbol\mu_{n,0},t)}.$$

Use a fixed mass attenuation coefficient for a material element. The ideal continuum satisfies
$$\phi_t(\mathbf D(\mathbf x_0,t))\det\mathbf K(\mathbf x_0,t)=\phi_0(\mathbf x_0).$$
For each Gaussian, the integrated attenuation $(2\pi)^{3/2}\rho_{n,t}\sqrt{\det\boldsymbol\Sigma_{n,t}}$ must be time invariant before support truncation. This is a local affine model of mass transport. Discrete voxel sums on a finite grid need not be constant. All dynamic render and volume paths use the transported peak as the backend opacity. Canonical queries use $\rho_n$.''')
s=s.replace('Do not change the backend or its physical conventions.', 'Keep the supplied native CUDA backend, normalized units and camera conventions unchanged. Update the Python integration for §2.2.')
s=s.replace('### 3.2 Model Integration (`cbct4d/gaussian/gaussian_model.py`)','### 3.2 Model integration in `cbct4d/gaussian/`')
s=s.replace('deformation-informed rendering and voxelization.', '''deformation-informed rendering and voxelization. The starter `render_query.py` passes reference peaks to the dynamic backends. Implement §2.2 for `render` at the fine stage with both covariance options and `query` at a physical timestamp. Gradients of the transported opacity must reach both the spatial and temporal grids.''')
s=s.replace('The verifier instruments this call.', '''The verifier instruments this call. At least one dynamic rendered image per scan must receive a finite nonzero gradient in the fit with $\\max |K-I|>10^{-6}$ over its CUDA Jacobians. Dummy calls do not qualify.''')
i=s.index('Before detector lag')
j=s.index('### 4.2',i)
s=s[:i]+r'''The normalized deposited signal is $X_k\sim\operatorname{Poisson}(I_0 F_k)/I_0$ independently per pixel. Each physical site has a slow dose state $A$ and two electronic lag states $H_j$, all initially zero. For row $v$ and column $u$, write $\overline A(u)=H^{-1}\sum_v A(v,u)$ for the column mean, where $H$ is detector height. The collection efficiency, saturating charge response, shared charge and accumulated dose obey
$$
L_k=0.65 A_{k-1}+0.35\overline A_{k-1},\qquad
\eta_k=[1+(0.14+0.18 f_k)L_k]^{-1},\qquad
Q_k=\frac{\eta_k X_k}{1+0.095 X_k},
$$
$$
S_k=0.84 Q_k+0.16 G(Q_k),\qquad A_k=0.92 A_{k-1}+0.08 X_k .
$$
The column mean broadcasts to all rows. $G$ is the same spatial operator as above. Electronic lag acts on shared charge. The delivered readout is
$$H_{kj}=r_{kj}H_{k-1,j}+(1-r_{kj})S_k,\qquad Y_k=(1-\sum_j b_j)S_k+\sum_j b_jH_{kj}+\epsilon_k,$$
$$\texttt{projections}_k=-\log\max(Y_k,1/I_0).$$
Here $\epsilon_k$ is independent normal read noise with standard deviation $\sigma_e/I_0$. The per-scan nuisance levels $I_0$ (7,000–28,000 photons) and $\sigma_e$ (8–16 counts) are unobserved. States follow hardware indices through gain jumps, spectrum changes and panel flex. A retention of one holds that electronic state, even at the initial exposure. Zero retention replaces it with the current shared charge. Neither affects $A$. Flagged sites are corrupted only after readout. All three states and the column mean still include the physical signal at those sites.

The public fixture has zero lag mixture, no collection loss or sharing, no noise and constant telemetry. It exercises shapes and integration only. Scored acquisitions have positive total lag mixture and use the full law.

''' + s[j:]
s=s.replace('including invalid pixels','including invalid pixels')
s=s.replace('The integrated renderer\'s two covariance paths must agree', '''On interleaved live scans, every committed image and shift must match isolated sequential replay to maximum absolute difference ≤ 1e-6.
- The integrated renderer's two covariance paths must agree''')
s=s.replace('- The continuous hook must return',r'''- Integration uses 128 Gaussians with positive peaks and an interior, nonrigid spline deformation. Each fine render path and dynamic query must make one corresponding CUDA backend call with opacity shape [128,1]. For each path let $a=\rho/\det K$ at the deformed Gaussians' reference centers. Maximum componentwise $|\hat a-a|/\max(a,10^{-8})$ must be ≤ 1e-4. For linearly spaced weights from 0.25 to 1.25 inclusive in Gaussian order, concatenate gradients of the weighted sum of opacities with respect to the spatial and temporal grids. Their Euclidean error relative to the gradient of the same sum of $a$, with reference norm floored at 1e-8, must be ≤ 1e-3.
- The continuous hook must return''')
s=s.replace('Clean reference volumes evaluate reference attenuation at the inverse-warped voxel centers.',r'Clean reference volumes use $\phi_0(\mathbf x_0)/\det K(\mathbf x_0,t)$ at inverse-warped voxel centers $\mathbf x_0$.')
s=s.replace('Held-out views use nominal camera offsets and no detector degradation.',r'''Held-out views use nominal offsets and no detector degradation. The six times are 0.09, 0.24, 0.41, 0.58, 0.75 and 0.91. Let $A$ be the scan arc in radians, $2\pi$ for full scans (last angle excluded) or the last minus first angle for short scans (endpoints included). For linearly interpolated training angle $\theta(t)$ the held-out angle is $\theta_0+((\theta(t)-\theta_0+0.37A)\bmod A)$.''')
s=s.replace('`preview_mae`','`preview_peak5`')
s=s.replace('Average absolute difference over all included pixels and views, including flagged defects.',r'''Let $e_k$ be the mean absolute difference over all included pixels of view $k$, including flagged defects. The scan score is $\max_{0\le i\le N_t-5}\frac15\sum_{k=i}^{i+4}e_k$ over all contiguous five-view windows, without wrapping. A scan exceeding the live ceiling fails immediately and is withheld from the offline worker. The other live scans are still assessed.''')
i=s.index('For displaced half-fan scans')
j=s.index('### 5.3',i)
s=s[:i]+'''Each per-scan limit applies to every acquisition, including half-fan scans. For each metric, pooled margin is 100 times one minus the ratio of the mean to the pooled ceiling. Worst-case margin uses the maximum scan error and the per-scan ceiling.

''' + s[j:]
p.write_text(s)
