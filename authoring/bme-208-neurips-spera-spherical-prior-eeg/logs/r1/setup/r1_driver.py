def acquire(net, config, spatial, ref_config, ref_spatial, name, seed):
    frames, offsets, faults, clean, labels, events = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    for packet, truth in stream(rng, name, ref_config, ref_spatial):
        G, X, d, e = truth
        before = record_digest(packet)
        kernel = spatial.PairwiseLegendreBias(config.EEGModelConfig()).requires_grad_(False)
        kernel.coeff.copy_(torch.tensor(packet["coeff"]))
        field = kernel.lead_field(packet["xyz"], packet["poles"])
        snap = field.copy()
        out = net.recover(packet, field)
        if not isinstance(out, tuple) or len(out) != 3:
            raise ValueError("expected triple")
        wave, clock, contact = out
        errors = validate_outputs(field, G, wave, clock, contact, *G.shape, 1, L, packet["gap"][0])
        if before != record_digest(packet) or not np.array_equal(snap, field):
            errors.append("input changed")
        if errors:
            raise ValueError(str(errors))
        frames.append(wave.copy())
        offsets.append(clock.copy())
        faults.append(contact.copy())
        clean.append(X)
        labels.append(d)
        events.append(e)
    hidden = dict(X=np.concatenate(clean, 1), clock=np.array(labels), contact=np.array(events))
    return packet, hidden, (np.concatenate(frames, 2), np.vstack(offsets), np.vstack(faults))


def aggregate(rows):
    return [float(np.mean([r[key] for r in rows])) for key in METRICS[:4]] + [
        float(np.sqrt(np.mean([r[key+"_brier"] for r in rows]))) for key in METRICS[4:]]


