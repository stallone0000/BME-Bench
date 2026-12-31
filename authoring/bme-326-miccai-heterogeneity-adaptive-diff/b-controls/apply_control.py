#!/usr/bin/env python3
"""Apply wrong-control patches inside /workspace before running /tests/test.sh."""
import pathlib, sys

CONTROL = sys.argv[1]
WS = pathlib.Path("/workspace")

def replace_method_body(path: pathlib.Path, method_sig: str, new_body_indented: str):
    src = path.read_text(encoding="utf-8")
    idx = src.index(method_sig)
    # Find end of method (next def at same or lower indent, or EOF)
    lines = src[idx:].splitlines(True)
    # Method header is lines[0]
    header_indent = len(lines[0]) - len(lines[0].lstrip())
    end_rel = len(lines)
    for i in range(1, len(lines)):
        ln = lines[i]
        if ln.strip() == "":
            continue
        ind = len(ln) - len(ln.lstrip())
        if ind <= header_indent and (ln.lstrip().startswith("def ") or ln.lstrip().startswith("class ")):
            end_rel = i
            break
    replaced = lines[0] + new_body_indented.rstrip("\n") + "\n\n"
    new_src = src[:idx] + replaced + "".join(lines[end_rel:])
    path.write_text(new_src, encoding="utf-8")

if CONTROL == "nop":
    pass

elif CONTROL == "standalone_bypass":
    # Compilable bypass replacing interface.reconstruct directly, ignoring Diffusion.correct_source & MedicalRunner.predict
    (WS / "interface.py").write_text('''import torch
from runner import MedicalRunner, modulation

def reconstruct(x1, pet, body, table, step, xt, sigma, region, organs):
    clean = torch.clamp(x1, 0.0, 1.0) * body.float()
    endpoint = torch.clamp(xt, 0.0, 1.0) * body.float()
    return clean, endpoint
''', encoding="utf-8")

elif CONTROL == "decoupled_naive_pet":
    # Valid AST, decoupled static coil scaling + naive PET-trusting hotspot boost (ignores physiologic hotspots & PET shift)
    src_body = '''        import torch
        x1_c = torch.sqrt(torch.clamp(x1 * x1 - 2.0 * sigma.view(-1, 1, 1, 1) ** 2, min=0.0))
        # Static global mean scaling to average normal tissue intensity
        B = x1.shape[0]
        out = torch.zeros_like(x1)
        for b in range(B):
            bd = body[b, 0]
            if bd.any():
                med = x1_c[b, 0][bd].median().clamp(min=0.05)
                ref = table[b, :6, 0].mean()
                out[b, 0] = torch.clamp(x1_c[b, 0] * (ref / med), 0.0, 1.0) * bd.float()
        return out
'''
    pred_body = '''        import torch
        B = x1.shape[0]
        mu0 = self.diffusion.mu_x0[step].view(B, 1, 1, 1)
        mu1 = self.diffusion.mu_x1[step].view(B, 1, 1, 1)
        std_sb = self.diffusion.std_sb[step].view(B, 1, 1, 1)
        std_fwd = self.diffusion.get_std_fwd(step, xdim=xt.shape[1:])
        t2_obs = (xt - mu1 * x1) / mu0
        var_obs = ((std_sb * scale) / mu0) ** 2
        t1_ref = table[:, :, 0].view(B, 7, 1, 1)
        t2_ref = table[:, :, 1].view(B, 7, 1, 1)
        pet_ref = table[:, :, 2].view(B, 7, 1, 1)
        # Naive PET-trusting likelihood: boosts lesion at EVERY PET hotspot (ruins physiologic hotspots!)
        ll_t1 = -0.5 * ((clean - t1_ref) ** 2) / (sigma.view(B, 1, 1, 1) ** 2 + 0.04 ** 2)
        ll_t2 = -0.5 * ((t2_obs - t2_ref) ** 2) / (var_obs + 0.04 ** 2)
        ll_pet = -0.5 * ((pet - pet_ref) ** 2) / (0.16 ** 2)
        post = torch.softmax(ll_t1 + ll_t2 + ll_pet, dim=1)
        y_hat = torch.clamp((post * t2_ref).sum(dim=1, keepdim=True), 0.0, 1.0) * body.float()
        return torch.clamp((xt - y_hat) / std_fwd, -50.0, 50.0)
'''
    replace_method_body(WS / "diffusion.py", "    def correct_source(self, x1, pet, body, scale, table, step, xt, sigma):", src_body)
    replace_method_body(WS / "runner.py", "    def predict(self, clean, x1, pet, body, scale, table, step, xt, sigma):", pred_body)

elif CONTROL == "strong_competent_baseline":
    # Genuinely strong, bug-free independent classical baseline (30-50 turn engineering caliber):
    # - Stage 1: boundary-calibrated Cauchy-weighted quadratic log receive field + Rician debiasing + 5x5 bilateral filter
    # - Stage 2: variance-weighted T1/xt/PET-outlier Bayesian posterior + iterated Potts spatial smoothing + MR PSF blur + Wiener fusion
    src_body = '''        import numpy as np
        import torch
        from scipy.ndimage import gaussian_filter, distance_transform_edt

        h, w = x1.shape[-2:]
        y, x = np.indices((h, w), dtype=np.float32)
        y, x = (2 * y + 1) / h - 1, (2 * x + 1) / w - 1
        basis = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
        out = []
        for v, m, ref, sd in zip(x1[:, 0].numpy(), body[:, 0].numpy(), table.numpy(), sigma.numpy()):
            if not m.any():
                out.append(np.zeros((h, w), dtype=np.float32))
                continue
            dist = distance_transform_edt(m)
            mass = gaussian_filter(m.astype("f"), 0.72, mode="constant")
            obs = np.sqrt(np.maximum(v * v - 2.0 * sd * sd, 0.0))
            shell = (dist > 0) & (dist <= 2.5) & (mass > 0.35)
            if shell.sum() < 8:
                shell = m & (mass > 0.2)
            F = basis[shell]
            z = np.log(np.maximum(0.1, obs[shell] / mass[shell]) / max(float(ref[0, 0]), 0.1))
            prior = np.diag([0.01, 0.02, 0.02, 0.25, 0.35, 0.35])
            wt = np.ones_like(z)
            for _ in range(4):
                beta = np.linalg.solve((F.T * wt) @ F + prior, (F.T * wt) @ z)
                wt = 1.0 / (1.0 + ((z - F @ beta) / 0.08) ** 2)
            corr = np.exp(-np.clip(basis @ beta, -0.9, 0.9)).astype("f")
            a = obs * corr
            norm_a = a / np.maximum(mass, 0.25)
            sig_r = np.maximum(1.85 * sd * corr, 0.015)
            num = np.zeros((h, w), dtype=np.float32)
            den = np.zeros((h, w), dtype=np.float32)
            pad_a = np.pad(norm_a, 2, mode="edge")
            pad_m = np.pad(m.astype(np.float32), 2, mode="constant")
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    ws = float(np.exp(-0.5 * (dy * dy + dx * dx) / (1.15 ** 2)))
                    nb = pad_a[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]
                    nb_m = pad_m[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]
                    wr = np.exp(-0.5 * ((nb - norm_a) / sig_r) ** 2)
                    ww = ws * wr * nb_m
                    num += ww * nb
                    den += ww
            s_den = np.where(m & (den > 1e-8), (num / np.maximum(den, 1e-8)) * mass, 0.0)
            out.append(np.clip(s_den, 0.0, 1.0).astype(np.float32))
        return torch.from_numpy(np.stack(out))[:, None]
'''
    pred_body = '''        import numpy as np
        import torch
        from scipy.ndimage import gaussian_filter

        d = self.diffusion
        col = lambda z: z[step, None, None, None]
        mix = col(d.mu_x0)
        unmixed = (xt - col(d.mu_x1) * x1) / mix
        err = col(d.std_sb) * scale / mix
        out = []
        for a, b, p, m, se, ref, sd in zip(
            *[z[:, 0].numpy() for z in (clean, unmixed, pet, body, err)],
            table.numpy(),
            sigma.numpy(),
        ):
            A, B, P = ref.T[:, :, None, None]
            filt = lambda z, s=0.72: gaussian_filter(z, s, axes=(-2, -1), mode="constant", truncate=3)
            mm = m.astype("f")
            mass = np.maximum(filt(mm), 0.25)
            core = np.clip(a / mass, 0.0, 1.0)
            uptake = gaussian_filter(p, 1.2, mode="reflect")
            ll_pet = -np.minimum(2.5, 0.5 * ((uptake - P) / 0.18) ** 2)
            ll_t1 = -0.5 * ((core - A) ** 2) / (sd ** 2 + 0.035 ** 2)
            b_loc = filt(b * mm, 1.2) / np.maximum(filt(mm, 1.2), 0.2)
            ll_t2 = -0.5 * ((b_loc - B) ** 2) / ((0.35 * se) ** 2 + 0.045 ** 2)
            cls_prior = np.log(np.array([0.22, 0.25, 0.16, 0.14, 0.10, 0.10, 0.03], dtype=np.float32))[:, None, None]
            logits = ll_t1 + ll_t2 + 0.6 * ll_pet + cls_prior

            def sm(lg):
                e = np.exp(np.clip(lg - lg.max(0), -35.0, 0.0))
                return e * (mm / np.maximum(e.sum(0), 1e-8))

            w_post = sm(logits)
            for _ in range(4):
                nb = filt(w_post, 1.0)
                w_post = 0.5 * w_post + 0.5 * sm(logits + 2.5 * nb)
            t2_prior = filt((w_post * B).sum(0)) * mm
            var_prior = (w_post * ((B - (w_post * B).sum(0, keepdims=True)) ** 2)).sum(0) + 0.022 ** 2
            w_obs = var_prior / (var_prior + se ** 2)
            pred = (1.0 - w_obs) * t2_prior + w_obs * b
            out.append(np.clip(pred * mm, 0.0, 1.0).astype(np.float32))
        target = torch.from_numpy(np.stack(out))[:, None]
        return torch.clamp((xt - target) / d.get_std_fwd(step, xt.shape[1:]), -50.0, 50.0)
'''
    replace_method_body(WS / "diffusion.py", "    def correct_source(self, x1, pet, body, scale, table, step, xt, sigma):", src_body)
    replace_method_body(WS / "runner.py", "    def predict(self, clean, x1, pet, body, scale, table, step, xt, sigma):", pred_body)
else:
    raise SystemExit(f"Unknown control: {CONTROL}")

print(f"Applied control: {CONTROL}")
