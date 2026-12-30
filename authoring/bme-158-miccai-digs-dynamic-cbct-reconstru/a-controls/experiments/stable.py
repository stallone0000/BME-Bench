from pathlib import Path
s=Path("physics_prior.sh").read_text()
s=s.replace('    density_raw = torch.nn.Parameter(inv_dens(torch.full((n_pts, 1), 0.008, device=dev)))','''    # Estimate integrated attenuation from the area-weighted calibrated views.
    pixel_area = math.prod(scanner_cfg["dDetector"]) * (scanner_cfg["DSO"]/scanner_cfg["DSD"])**2
    integral = projs_clean.sum((1,2)).median() * pixel_area
    initial_peak = integral / (n_pts * (2*math.pi)**1.5 * (.030*vol_extent)**3)
    density_raw = torch.nn.Parameter(inv_dens(initial_peak.clamp_min(.0005).expand(n_pts,1)))''')
s=s.replace('0.036 * vol_extent','0.030 * vol_extent').replace('[density_raw], "lr": 0.0300','[density_raw], "lr": 0.0080').replace('[density_raw], "lr": 0.0250','[density_raw], "lr": 0.0060').replace('0.0038, 0.025,','0.0038, 0.006,')
s=s.replace('cur_sc[top_idx] * 0.72', 'cur_sc[top_idx] * 0.88').replace('cur_dn[top_idx] * 0.52','cur_dn[top_idx] * (0.5 / 0.88**3)')
s=s.replace('                w_m = valid_mask[idx]', '                w_m = 0.75 + 0.25 * valid_mask[idx]')
s=s.replace('0.0016 * l_ssim','0.00065 * l_ssim')
Path('../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/solution/solve.sh').write_text(s)
