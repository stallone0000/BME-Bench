def power_losses(frames, truth, D, A):
    # At a fully unobserved zone integrate the actual squared error,
    # including conditional variance, over all 625 remaining paths.
    voltage = np.sum((D - truth["C_true"]) ** 2, axis=-1)
    envelope = np.sum((A - truth["B_true"]) ** 2, axis=-1)
    atoms = compute_scale_embeddings(frames[0]["book"], frames[0]["kernels"])
    paths = atoms[1]
    for scale in atoms[2:]:
        paths = paths[..., None, :] + scale
    for t, k, q in truth["outage_events"]:
        ch = REF_TOPO["zone_chs"][k]
        anc = REF_TOPO["ch_anc"][ch]
        local = frames[t]["local_p"]
        weight = (q[None, :, None, None, None]
                  * local[anc[:, 1], :, :, None, None]
                  * local[12 + anc[:, 2], None, :, :, None]
                  * local[48 + anc[:, 3], None, None, :, :]).reshape(len(ch), 625)
        c = paths.reshape(-1, 6) + atoms[0, truth["x_true"][t, 0]]
        b = np.linalg.norm(c.reshape(-1, 3, 2), axis=-1)
        for target, estimate, values in ((voltage, D, c), (envelope, A, b)):
            y = estimate[t, ch]
            target[t, ch] = (np.sum(y*y, axis=1)
                             - 2 * np.sum(y * (weight @ values), axis=1)
                             + weight @ np.sum(values*values, axis=1))
    return float(voltage.mean()/2), float(envelope.mean()/2)


