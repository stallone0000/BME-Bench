import torch

LEAD_IDX = {"I":0,"II":1,"III":2,"aVR":3,"aVL":4,"aVF":5,"V1":6,"V2":7,"V3":8,"V4":9,"V5":10,"V6":11}


def interlead_constraint_loss(gen_ecg_one, sim_ecg_one,
                              cycle_len=61,
                              use_delta_t=True,
                              sampling_rate=102.4,
                              lead_idx=LEAD_IDX):
    if not torch.is_tensor(gen_ecg_one):
        gen_ecg_one = torch.as_tensor(gen_ecg_one)
    if not torch.is_tensor(sim_ecg_one):
        sim_ecg_one = torch.as_tensor(sim_ecg_one, dtype=gen_ecg_one.dtype, device=gen_ecg_one.device)
    else:
        sim_ecg_one = sim_ecg_one.to(device=gen_ecg_one.device, dtype=gen_ecg_one.dtype)

    g = gen_ecg_one
    s = sim_ecg_one

    dg = g[..., 1:] - g[..., :-1]
    ds = s[..., 1:] - s[..., :-1]
    if use_delta_t:
        dt = 1.0 / float(sampling_rate)
        dg = dg / dt
        ds = ds / dt

    I, II, III = lead_idx["I"], lead_idx["II"], lead_idx["III"]
    aVR, aVL, aVF = lead_idx["aVR"], lead_idx["aVL"], lead_idx["aVF"]

    r1 = dg[I]   - (ds[II] - ds[III])
    r2 = dg[II]  - (ds[I]  + ds[III])
    r3 = dg[III] - (ds[II] - ds[I])
    r4 = dg[aVR] - (-(ds[I]  + ds[II]) * 0.5)
    r5 = dg[aVL] - ((ds[I]  - ds[III]) * 0.5)
    r6 = dg[aVF] - ((ds[II] + ds[III]) * 0.5)

    res = torch.stack([r1, r2, r3, r4, r5, r6], dim=0)
    return (res ** 2).mean()


