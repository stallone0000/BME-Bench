    with torch.no_grad():
        signals = torch.tensor(np.concatenate([X[None], wave]), dtype=torch.float32)
        z, pat = ref_views.encode_teacher_targets(
            ref_teacher, signals, coords.expand(S+1, -1, -1),
            c_idx.expand(S+1, -1), t_idx.expand(S+1, -1), pad.expand(S+1, -1))
        z_clean_np = z[0].double().numpy()
        z_acc = z[1:].double().sum(0).numpy()
        views = ref_views.compute_logspec_view(pat.flatten(0, 1), fs=200).reshape(S+1, pat.shape[1], -1)
        views = views / views.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sim = (views @ views.transpose(-1, -2)) / .1
        sim.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
        prob = torch.softmax(sim, dim=-1).double().numpy()
        q = prob[0]
        p_rel_acc = prob[1:].sum(0)
        windowed = (pat - pat.mean(-1, keepdim=True)) * torch.hann_window(200)
        fft = torch.fft.rfft(windowed, dim=-1)
        powers = torch.log((fft.real**2 + fft.imag**2).clamp_min(1e-6))[..., 1:46].double().numpy()
        logp_clean, logp_members = powers[0], powers[1:]

