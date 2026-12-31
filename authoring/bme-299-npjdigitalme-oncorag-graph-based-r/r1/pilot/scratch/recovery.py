def _amplification(rng, spec, owner, cellularity):
    """Synthetic fragment integrity panel and orthogonal target recovery controls.

    owner is slice x report, including the register. Only observations leave here.
    The hidden amount is in log2 expected amplifiable tumor genome equivalents.
    """
    T, K = owner.shape
    B = T - 1
    M = 12
    # Regimes combine distinct tissue/metadata failures with instrument drift.
    drift, noise, fragmentation, dropout = spec["lab"]
    z = rng.standard_normal
    length = np.linspace(-1, 1, M)
    target = rng.uniform(-1, 1, (B, 2))
    # Block-specific accessibility and relative dosage, shared across sections.
    profile = .24 * z((K, M))
    block_yield = 7.65 + .60 * z(K)
    loss = np.clip(fragmentation + .46 * z(K), .12, 2.3)
    slope = np.maximum(.05, loss[owner] + .18 * z((T, K)))
    mass = block_yield[owner] + .74 * z((T, K)) - .45 * (slope - 1)
    # Changing calibration curves and probe biases are shared across a plate.
    gain = drift * z((T, 1))
    tilt = .65 * drift * z((T, 1))
    jump = rng.integers(2, T)
    gain[jump:] += drift * rng.normal()
    tilt[jump:] += .55 * drift * rng.normal()
    bias = gain + tilt * length + .38 * z((T, M))
    ladder = (mass[..., None] - slope[..., None] * length + profile[owner]
              + bias[:, None] + noise * z((T, K, M)))
    blank = bias + .23 * z((T, M))
    # Independent target spike controls reflect primer recovery; sample-specific
    # inhibition adds scatter. A second assay measures total template noisily.
    efficiency = -.25 + .48 * z((B, 2))
    recovery = efficiency + .22 * z((B, 2))
    total = (mass[1:, :, None] - slope[1:, :, None] * target[:, None]
             + efficiency[:, None] + .16 * z((B, K, 2)))
    assay = total + .56 * z(total.shape)
    assay[rng.random(total.shape) < dropout] = np.nan
    qc = dict(ladder=ladder, reference=blank, length_bp=150 + 70 * target,
              recovery=recovery, bulk=assay)
    return qc, total + np.log2(cellularity[1:, :, None])


