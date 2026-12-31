from pathlib import Path
a=Path(__file__).resolve().parent.parent
root=a.parents[1]
t=root/'tasks'/a.name
prior=root/'easy-pool'/(a.name+'__round-1')
s=(prior/'environment/CONTRACT.md').read_text()
s=s.replace('Intermittent focal pacing in a cardiac sheet','Focal pacing under moving, time-integrating optics')
s=s.replace('Python 3 runs the submitted estimator once per batch in a single interpreter.', '''Python 3 runs the submitted estimator once per batch in a single interpreter. Two independent fresh interpreters also process the same B=8 prefix of one batch. The maximum absolute difference across these two outputs must be at most 1e-10.''')
s=s.replace('Scientific accuracy determines the score within this budget.', '''The two builds (partition probe and transfer driver) each have 60 seconds. The partition and transfer runs have 15 and 30 seconds respectively. The estimator has 420 seconds total across the eight batches, plus up to 60 seconds for each repeatability probe, subject to the overall limit. These are wall times. The sum of the verifier and main estimator peak resident sizes must also be at most 3072 MiB. Builds, transfer and estimation run unprivileged. Use only the provided function arguments as experimental data. The estimator must not create files, launch processes or open connections. The harness writes the outputs.''')
s=s.replace('All columns are available together.', 'All columns of the current batch are available together.')
s=s.replace('The shoulder has 8–15% of the mixture weight, a displacement of about 1–1.6 principal standard deviations and similar widths.', '''Both Gaussians share orthogonal principal axes. The shoulder has weight α in [0.08,0.15], the main component has weight 1−α. In local principal coordinates z relative to the main center, the main profile is exp(−0.5 Σ_i (z_i/σ_i)²). For the shoulder replace z by z−δ and σ_i by h_i σ_i, where sqrt(Σ_i (δ_i/σ_i)²) is in [1,1.6] with arbitrary direction and each h_i is in [0.9,1.12].''')
s=s.replace('No fault label is supplied or requested.', '''This shot is called the loss shot.
* Exactly one **different** shot in that quartet has an optical shadow at one contact. The shadowed site can be the same site as the electrical failure on the loss shot. The entire shadow shot is electrically intact. The remaining two shots, called quiet shots, have neither event. All four retain the usual amplitude fluctuations and optical variability. Neither event is labelled. Return doses only.''')
s=s[:s.index('Frame f=')]+'''Frames f=0,1,2 end at (f+1) dt. Let v_tj be the mean of the four local voltages in cell j at step t, including the supplied initial field at t=0. Pixel i has nominal center r_i=(x+0.5,y+0.5) in tissue units and plane coordinates p_i=(1,2*r_ix/n−1,2*r_iy/n−1).

Each shot has a hidden exposure setting λ, mid-frame translation s, translation increment a and log sensitivity coefficients c. The exposure is a weighted integration of consecutive voltage states. The same exposure setting is used on all three frames of that shot. Two shutter modes give λ in [0.02,0.15] or [0.34,0.47]. The mode can switch between any two shots. Each component of s is in [−0.65,0.65] cells and each component of a is in [−0.5,0.5] cells per exposure. The absolute bounds on c are (0.23,0.17,0.17).

The shadow is fixed in tissue coordinates. On a shadow shot, let μ be the main center of the shadowed contact and D in [0.4,0.75] its hidden fractional depth. At all three exposures the collection factor is T_j = 1 − D exp(−||r_j − μ||² / 8). On every other shot T_j = 1. This factor acts on the entire local optical signal including residual tissue activation. It has no effect on the physical trajectory. The noiseless camera model is

    L_fj = T_j ((1−λ) v_(f+1),j + λ v_fj)
    K_fij = exp(−||r_j − r_i − s − (f−1) a||² / (2 blur²))
    frame_fi = exp(p_i · c) sum_j(K_fij L_fj) / sum_j K_fij + p_i · d_f

'''+s[s.index('Here j runs'):]
s=s.replace('Regimes vary tissue parameters, preactivation, footprint geometry, optical quality and artifact rates.', 'Regimes vary tissue parameters, preactivation, footprint geometry, optical quality, artifact rates, motion along each axis, shutter mode frequencies, shadow depth and the frequency with which the two events affect the same contact.')
s=s.replace('The authoritative tissue operators are in `sheet.py` and `native.cc`.', '''The authoritative tissue operators are in `sheet.py` and `native.cc`. At each node w_next = (w_old + 40 dt u_old)/(1 + 4 dt) and current = 19.5 u_old (u_old − 0.013)(u_old − 1) + w_next. The explicit assembly in `sheet.operators` defines every matrix entry and the face orientation.''')
s=s[:s.index('* **Loss**')]+'''* For each quartet let m be the cellwise arithmetic mean of e over just its two quiet shots. All three contrast metrics use the true event assignments.
* **Loss** is full-sheet RMS(e_loss − m) once per quartet. It measures missed electrical change.
* **Shadow** is full-sheet RMS(e_shadow − m) once per quartet. It penalizes apparent electrical changes due to local attenuation.
* **Quiet** is full-sheet RMS(e − m) separately on each of the two quiet shots. It measures spurious variation and missed fluctuations.
* **Late** is full-sheet RMS of the difference between predicted and true unblurred cell means at time 7 dt.

Within a regime, average Core, Spill and Late over B shots, Loss and Shadow over B/4 quartets, and Quiet over B/2 shots. '''+s[s.index('The pooled value'):]
s=s.replace('| Intact |','| Shadow |').replace('| Charge |','| Quiet |')
(t/'environment/CONTRACT.md').write_text(s)
