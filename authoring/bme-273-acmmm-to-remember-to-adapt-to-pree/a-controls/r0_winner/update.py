from scipy.fft import dct
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


def _sensor_scale(samples, cosine):
    """Estimate white noise after removing coherent spatial activity."""
    high = cosine[165:]
    power = high.T @ high / len(high)
    covariance = samples.T @ samples / len(samples)
    variance = np.diag(power).copy()
    floor = max(np.median(variance) * 0.025, 1e-10)
    for _ in range(3):
        scale = np.sqrt(variance.clip(floor))
        normalized = covariance / np.outer(scale, scale)
        values, vectors = eigh(normalized)
        signals = vectors[:, -5:][:, values[-5:] > 1.6]
        residual = np.eye(30) - signals @ signals.T
        projected = residual @ (power / np.outer(scale, scale)) @ residual
        variance *= np.linalg.solve(residual ** 2 + 0.015 * np.eye(30),
                                    np.diag(projected) + 0.015).clip(0.25, 4)
        variance = variance.clip(floor)
    return np.sqrt(variance)


def _perfusion_model(scale):
    """Parameterize skin sensitivity with exact reference and green constraints."""
    free_channels = np.r_[0:22, 23]
    transform = np.eye(30)[:, free_channels]
    transform[22, free_channels % 3 == 1] = -1
    nominal = np.r_[np.tile([0.4, 1.0, 0.26], 8), np.zeros(6)]
    variance = np.tile([0.17, 0.37, 0.14], 8)[free_channels] ** 2
    return nominal / scale, transform / scale[:, None], variance


def _pulse_candidate(data, scale):
    """Find a pulse direction with concentrated fundamental and harmonics."""
    length = len(data)
    taper = np.sin(np.pi * (np.arange(length) + 0.5) / length)
    ft = np.fft.rfft(data * taper[:, None], n=600, axis=0)
    # The frame count and zero padding give a 0.05 Hz analysis grid.
    frequencies = np.fft.rfftfreq(600, 1 / 30)
    search = np.arange(0.65, 2.76, 0.05)
    spectrum = np.einsum("fi,fj->fij", ft, ft.conj()).real
    spectrum[1:-1] *= 2
    spectrum /= 600 * (taper @ taper)
    total = spectrum.sum(axis=0)
    eigenvalues, eigenvectors = eigh(total)
    informative = eigenvalues[-5:] > 1.65
    if not informative.any():
        informative[-1] = True
    basis = eigenvectors[:, -5:][:, informative]
    nominal, transform, prior = _perfusion_model(scale)
    outside = np.eye(30) - basis @ basis.T
    design = outside @ transform
    optical_prior = np.linalg.solve(design.T @ design + np.diag(1 / prior) * 0.045,
                                    -design.T @ outside @ nominal)
    nominal += transform @ optical_prior
    basis = basis / np.sqrt(eigenvalues[-5:][informative].clip(1.0))
    spectrum = (basis.T @ spectrum @ basis).reshape(len(ft), -1)

    fundamental = np.exp(-0.5 * ((frequencies - search[:, None]) / 0.205) ** 4)
    second = np.exp(-0.5 * ((frequencies - 2 * search[:, None]) / 0.36) ** 4)
    third = np.exp(-0.5 * ((frequencies - 3 * search[:, None]) / 0.49) ** 4)
    band = np.maximum.reduce([fundamental, 0.78 * second, 0.60 * third])
    size = basis.shape[1]
    contrast = (band @ spectrum).reshape(-1, size, size)
    # Subtract white noise power from the comparison between candidate bands.
    contrast -= band.mean(axis=1)[:, None, None] * (basis.T @ basis)
    _, directions = np.linalg.eigh(contrast)
    directions = directions[:, :, -2:]
    physical = np.einsum("ij,fjk->fik", basis, directions)
    variance = (1 - (physical ** 2).sum(axis=1)).clip(0.03)
    explained = np.einsum("fik,fij,fjk->fk", directions, contrast, directions) / variance
    main_band = (fundamental @ spectrum).reshape(-1, size, size)
    main_power = np.einsum("fik,fij,fjk->fk", directions, main_band, directions)
    coupling = np.abs(np.einsum("i,fik->fk", nominal, physical)) / np.sqrt(variance)
    calibration_spread = np.r_[np.tile([0.20, 0.38, 0.16], 8), np.zeros(6)] / scale
    uncertainty = np.sqrt(0.17 ** 2 + np.einsum(
        "i,fik->fk", calibration_spread ** 2, physical ** 2) / variance)
    mismatch = (coupling - 1) / uncertainty
    scores = explained + 0.16 * np.minimum(main_power / variance, 1)
    scores -= 0.09 * np.log1p(mismatch ** 2)
    winner, column = np.unravel_index(np.argmax(scores), scores.shape)
    return search[winner], physical[winner, :, column]


def _phase_residual(data, rate, direction):
    """Use a smooth phase fit to retain nuisance energy near the pulse bands."""
    length = len(data)
    time = (np.arange(length) - (length - 1) / 2) / 30
    carrier = np.exp(2j * np.pi * rate * time)
    lag = np.arange(-65, 66) / 30
    weights = np.exp(-0.5 * (lag / 0.68) ** 2)
    baseband = np.convolve((data @ direction) * carrier.conj(), weights, mode="same")
    amplitude = np.abs(baseband)
    phase = np.unwrap(np.angle(baseband))
    duration = time / max(abs(time))
    polynomial = np.column_stack((np.ones(length), duration, duration ** 2, duration ** 3))
    reliable = np.hanning(length) * amplitude
    fitted, _, _, _ = np.linalg.lstsq(
        reliable[:, None] * polynomial, reliable * phase, rcond=1e-8)
    phase = 2 * np.pi * rate * time + polynomial @ fitted
    harmonics = phase[:, None] * np.arange(1, 4)
    tones = np.column_stack((np.cos(harmonics), np.sin(harmonics)))
    envelope = np.column_stack((polynomial[:, :2], np.cos(2 * np.pi * 0.23 * time),
                                np.sin(2 * np.pi * 0.23 * time)))
    model = (tones[:, :, None] * envelope[:, None, :]).reshape(length, -1)
    model -= model.mean(axis=0)
    basis, _ = np.linalg.qr(model)
    projected = basis.T @ data
    return (data.T @ data - projected.T @ projected) / length - (
        (length - basis.shape[1]) / length) * np.eye(30)


def _disturbance(data, cosine, rate, direction, saved, previous, prior):
    """Estimate nuisance transfers with the pulse bands downweighted."""
    length = len(data)
    frequencies = np.arange(length) * 15 / length
    keep = np.ones(length)
    for harmonic, width in enumerate((0.25, 0.43, 0.61), start=1):
        distance = np.abs(frequencies - harmonic * rate)
        keep *= 1 - np.exp(-0.5 * (distance / width) ** 4)
    # A time taper reduces leakage from the pulse at the clip boundaries.
    taper = np.sin(np.pi * (np.arange(length) + 0.5) / length)
    tapered = dct(data * taper[:, None], axis=0, norm="ortho")
    weights = keep * (1 + 2.5 * np.exp(-0.5 * (frequencies / 0.51) ** 6))
    weighted = tapered * np.sqrt(weights[:, None] / (taper @ taper))
    outside = weighted.T @ weighted - weights.mean() * np.eye(30)

    # Preserve evidence for nuisance sources with energy inside the stop bands.
    # Remove a smooth estimate of the pulse waveform before using those samples.
    pulse = cosine @ direction
    pulse = (1 - keep) * pulse
    pulse[0] = 0
    residual = cosine - np.outer(pulse, (pulse @ cosine) / max(pulse @ pulse, 1e-10))
    remaining = residual.T @ residual / length - np.eye(30)
    phase_residual = _phase_residual(data, rate, direction)
    outside = 0.74 * outside + 0.26 * phase_residual
    composite = 0.82 * outside + 0.18 * remaining
    accumulated = outside if prior is None else prior + outside
    if saved is None:
        strength, axes = eigh(composite)
        strength = strength[-4:]
        active = strength > 0.36
        return axes[:, -4:][:, active], strength[active], accumulated

    past_axes, singular, _ = np.linalg.svd(saved, full_matrices=False)
    # Regress onto the previously identified nuisance coordinates. The ridge
    # retains poorly excited directions and prevents fitting white noise.
    projection = np.eye(30) - past_axes @ past_axes.T
    blend = accumulated if prior is None else accumulated + 0.6 * outside
    if prior is not None:
        composite = blend
    inside = past_axes.T @ composite @ past_axes
    values, vectors = eigh(inside)
    ridge_inverse = (vectors / (values.clip(0) + 4.0)) @ vectors.T
    innovation = projection @ composite @ past_axes @ ridge_inverse
    # With a clean saved pulse direction, improvements orthogonal to it
    # can use the whole exposure, even at a coincident nuisance frequency.
    perfusion = projection @ previous
    perfusion /= max(np.linalg.norm(perfusion), 1e-10)
    clean_outside = projection - np.outer(perfusion, perfusion)
    full = data.T @ data / len(data) - np.eye(30)
    nuisance_coords = past_axes - np.outer(previous, (previous @ past_axes) /
                                           max(previous @ previous, 1e-10))
    coords = past_axes.T @ nuisance_coords
    if coords.size and np.linalg.eigvalsh(coords)[0] > 0.20:
        nuisance_coords = np.linalg.solve(coords, nuisance_coords.T).T
        interior = nuisance_coords.T @ full @ nuisance_coords
        eig, vec = eigh(interior)
        inverse = (vec / (eig.clip(0) + 6.0)) @ vec.T
        full_innovation = clean_outside @ full @ nuisance_coords @ inverse
        innovation = 0.80 * innovation + 0.20 * full_innovation
    # Preserve strength on directions that temporarily disappear.
    movement = np.linalg.norm(innovation, axis=0)
    innovation *= np.minimum(1.0, 0.10 / np.maximum(movement, 1e-10))
    updated = past_axes + 0.58 * innovation
    basis, _, _ = np.linalg.svd(updated * singular, full_matrices=False)
    if len(singular) < 4:
        complement = clean_outside
        unexplained = complement @ composite @ complement
        added, directions = eigh(unexplained, subset_by_index=(26 + len(singular), 29))
        active = added > 0.75
        extra = directions[:, active]
        extra -= basis @ (basis.T @ extra)
        basis, _ = np.linalg.qr(np.column_stack((basis, extra)))
        return basis, np.r_[singular ** 2, added[active]], accumulated
    return basis, singular ** 2, accumulated


def _refine_initial_axes(data, outside, sensitivity, axes, values):
    """Use all frequencies for the portion of the transfers orthogonal to pulse."""
    if axes.shape[1] != 4:
        return axes
    pulse = sensitivity / max(np.linalg.norm(sensitivity), 1e-10)
    complement = np.eye(30) - np.outer(pulse, pulse)
    full = data.T @ data / len(data) - np.eye(30)
    strength, projected = eigh(complement @ full @ complement, subset_by_index=(26, 29))
    if strength[0] < 0.65:
        return axes
    mapping = projected.T @ axes
    if np.linalg.svd(mapping, compute_uv=False)[-1] < 0.55:
        return axes
    # Regress the pulse-parallel transfer against the nuisance coordinates
    # using only the pulse-excluded covariance.
    predicted = np.linalg.solve(mapping.T, axes.T @ pulse)
    inside = projected.T @ outside @ projected
    cross = projected.T @ outside @ pulse
    curvature, vectors = eigh(inside)
    ridge = 0.85
    correction = (vectors / (curvature.clip(0) + ridge)) @ (
        vectors.T @ (cross - inside @ predicted))
    revised = projected + np.outer(pulse, predicted + correction)
    transfer = 0.40 * revised @ mapping + 0.60 * axes
    refined, _, _ = np.linalg.svd(transfer * np.sqrt(values), full_matrices=False)
    return refined


def _signature(data, cosine, rate, direction, axes, scale, state):
    """Fit the pulse signature with nuisance directions treated as uncertain."""
    projector = np.eye(30) - axes @ axes.T
    clean = cosine @ projector
    covariance = clean.T @ clean / len(data)
    _, vectors = eigh(covariance)
    head = vectors[:, -1]
    if head @ direction < 0:
        head = -head
    if np.dot(head[:24], np.tile([0.4, 1, 0.26], 8) / scale[:24]) < 0:
        head = -head

    # Restrict the regression to pulse frequencies. A broad cosine-domain mask
    # includes the amplitude modulation, harmonics and endpoint leakage.
    frequency = np.arange(len(data)) * 15 / len(data)
    in_band = np.zeros(len(data))
    for harmonic, width in enumerate((0.42, 0.66, 0.86), start=1):
        band = np.exp(-0.5 * ((frequency - harmonic * rate) / width) ** 4)
        in_band = np.maximum(in_band, band)
    coeff = clean @ head
    raw_power = (coeff @ coeff) / len(data)
    band_power = ((coeff ** 2) @ in_band) / len(data)
    band_noise = in_band.mean()
    # Include power from outside the mask when it is consistent with the
    # leakage of a finite exposure, and discount incoherent excess power.
    extras = np.clip(raw_power - 1 - (band_power - band_noise),
                     -0.026 * band_power, 0.045 * band_power)
    power = max(band_power - band_noise + extras, 0.04)
    amplitude = np.sqrt(power)
    cross = (coeff * in_band) @ clean / len(data) - band_noise * head
    cross += (power - cross @ head) * head

    nominal, transform, variance = _perfusion_model(scale)
    design = projector @ transform
    target = cross / amplitude - projector @ nominal
    information = design.T @ design
    moment = design.T @ target
    if state is not None:
        information += state["information"]
        moment += state["moment"]
    coef = np.linalg.solve(information + np.diag(1 / variance) / len(data), moment)
    a = (nominal + transform @ coef) * scale
    return a, information, moment


def _optical_head(evidence, memory):
    samples, cosine, _ = evidence
    estimated_scale = _sensor_scale(samples, cosine)
    setups = memory.setdefault("setups", [])
    state = None
    # Compare the observed coherent activity against the full optical
    # subspace of each stored setup, including its perfusion direction.
    best = np.inf
    for setup in setups:
        scale = setup["scale"]
        noise_change = np.sqrt(np.mean(np.log(estimated_scale / scale) ** 2))
        data = samples / scale
        covariance = data.T @ data / len(data)
        basis, _ = np.linalg.qr(setup["signal_span"] / scale[:, None])
        complement = np.eye(30) - basis @ basis.T
        unexplained = complement @ covariance @ complement
        departure = max(eigh(unexplained, subset_by_index=(29, 29), eigvals_only=True)[0]
                        - 1.65, 0)
        score = noise_change + 0.078 * np.log1p(departure)
        drift_budget = 14.0 - 38.0 * noise_change
        if score < min(best, 0.33) and noise_change < 0.24 and departure < drift_budget:
            state, best = setup, score

    scale = estimated_scale if state is None else np.sqrt(
        (estimated_scale ** 2 + state["count"] * state["scale"] ** 2) /
        (state["count"] + 1))
    data = samples / scale
    normalized_cosine = cosine / scale
    previous = None if state is None else state["a"] / scale
    saved = None if state is None else state["transfers"] / scale[:, None]
    if saved is None:
        rate, direction = _pulse_candidate(data, scale)
    else:
        basis, _ = np.linalg.qr(saved)
        informed = previous - basis @ (basis.T @ previous)
        if np.linalg.norm(informed) > 0.6:
            direction = informed / (informed @ previous)
            ft = np.fft.rfft((data @ direction) * np.hanning(len(data)), n=600)
            grid = np.fft.rfftfreq(600, 1 / 30)
            fundamental = np.abs(ft) ** 2
            band = (grid >= 0.65) & (grid <= 2.75)
            rate = grid[band][np.argmax(fundamental[band])]
        else:
            rate, direction = _pulse_candidate(data, scale)

    prior = None if state is None else state["outside"] / np.outer(scale, scale)
    axes, values, accumulated = _disturbance(
        data, normalized_cosine, rate, direction, saved, previous, prior)
    a, information, moment = _signature(data, normalized_cosine, rate, direction,
                                         axes, scale, state)
    count = 1
    if state is None:
        axes = _refine_initial_axes(data, accumulated, a / scale, axes, values)
        a, information, moment = _signature(
            data, normalized_cosine, rate, direction, axes, scale, state)
        state = {}
        setups.append(state)
    else:
        count = state["count"] + 1
    signal_covariance = data.T @ data / len(data) - np.eye(30)
    if count > 1:
        signal_covariance += state["signal_covariance"] / np.outer(scale, scale)
    signal_power, signal_axes = eigh(signal_covariance, subset_by_index=(25, 29))
    signal_span = scale[:, None] * signal_axes[:, signal_power > 0.45]
    state.update(scale=scale, transfers=scale[:, None] * axes * np.sqrt(values),
                 a=a, count=count, information=information, moment=moment,
                 outside=accumulated * np.outer(scale, scale), signal_span=signal_span,
                 signal_covariance=signal_covariance * np.outer(scale, scale))

    # Minimize detector noise subject to calibrated gain, with a large
    # quadratic cost for coupling to the tracked disturbance patterns.
    sensitivity = a / scale
    penalty = 150 * values.clip(0.7, 15)
    weighted = sensitivity - axes @ ((penalty / (1 + penalty)) * (axes.T @ sensitivity))
    head = weighted / scale / max(sensitivity @ weighted, 1e-10)
    if np.linalg.norm(head) > 1.93:
        # Keep the requested gain feasible under the proposal norm limit.
        eigenvalues, eigenvectors = eigh(
            np.diag(scale ** 2) + (scale[:, None] * axes * penalty) @
            (scale[:, None] * axes).T)
        coordinates = eigenvectors.T @ a
        low, high = 0.0, max(eigenvalues[-1], 1.0)
        for _ in range(20):
            middle = (low + high) / 2
            candidate = coordinates / (eigenvalues + middle)
            candidate /= max(coordinates @ candidate, 1e-10)
            if np.linalg.norm(candidate) > 1.93:
                low = middle
            else:
                high = middle
        candidate = coordinates / (eigenvalues + high)
        head = eigenvectors @ candidate / max(coordinates @ candidate, 1e-10)
    return head.reshape(10, 3), a


def _bounded(head):
    return head * min(1.0, 1.9999995 / max(np.linalg.norm(head), 1e-15))


def propose(evidence, student, teacher, memory):
    """Return the base head after compensating for the impending update."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        head, signature = _optical_head(evidence, memory)
        desired = _bounded(head)
        base = _bounded(desired - 0.8 * student)
        # Evaluate the deterministic residual rule on disposable state. Two
        # corrections are enough for the small, per-row bounded engine step.
        trial = RppgEstimatorTrainer()
        video = evidence[2]
        best, error = base, np.inf
        for _ in range(3):
            trial.student = torch.tensor(student, dtype=torch.float32)
            trial.teacher = torch.tensor(teacher, dtype=torch.float32)
            effective = trial.continue_tta(video, base)
            difference = desired - effective
            gain_error = (signature @ difference.ravel()) / max(
                signature @ desired.ravel(), 0.2)
            cost = np.linalg.norm(difference) + 0.5 * abs(gain_error)
            if cost < error:
                best, error = base, cost
            if error < 1e-5:
                break
            base = _bounded(base + difference)
        return best
