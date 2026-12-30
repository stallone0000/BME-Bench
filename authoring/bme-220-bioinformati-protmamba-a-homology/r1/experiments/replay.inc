    """Compare both decoder precisions and the six shared downstream channels."""
    n = len(Q)
    preview_and_full = np.stack([np.floor(Q), Q], axis=1)
    drive = (preview_and_full - cal[:, None, :, 0])[..., None] * cal[:, None, :, 4:7]
    for t in range(1, n):
        drive[t] += cal[t, :, 1:4] * drive[t-1]
    read = (drive[:, 1] * cal[:, :, 7:10]).sum(-1)
    shared = (read[:, 0::2] + read[:, 1::2]) / np.sqrt(2.)
    for t in range(1, n):
        shared[t] += .985 * shared[t-1]
    moved = read[moved_prev_idx] + .65 * shared[moved_prev_idx].repeat(2, axis=1)
    energy = np.square(drive)
    joint = np.square(shared)
    per_token = (energy.sum((1, 2, 3)) + joint.sum(1)) / 78
    tail = np.zeros(n)
    first = 0
    for last in handoff_idx:
        tail[max(first, last-3):last] = 1
        tail[last] = 4
        first = last+1
    return {
        "finite": bool(np.isfinite(drive).all() and np.isfinite(shared).all()),
        "max_abs_E": float(max(np.abs(drive).max(), np.abs(shared).max())),
        "preview": float(energy[:, 0].mean()),
        "full": float(energy[:, 1].mean()),
        "shared": float(joint.mean()),
        "moved": float(np.square(moved).mean()) if moved.size else 0.,
        "handoff": float(np.dot(tail, per_token) / tail.sum()),
    }

