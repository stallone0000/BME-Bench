from pathlib import Path
s=Path('centroid.sh').read_text()
s=s.replace('0.35 * torch.cos','0.12 * torch.cos').replace('0.28 * torch.sin','0.12 * torch.sin').replace('0.22 * (tk','0.10 * (tk')
s=s.replace('            weight = torch.exp(-1.4*(x*x+y*y+z*z))','''            weight = torch.exp(-1.5*(x*x + (y-.1)**2 + (z+.1)**2))
            # Reduced excursion adjacent to the posterior spinal column.
            weight *= 1 - .75*torch.exp(-10*(x*x + (y+.4)**2))''').replace('v_grid[...,0] = .19','v_grid[...,0] = .23').replace('[x*.6, .45+y*.7, z-1]', '[x*.8, .55+y*.8, 1.4*z-.85]')
s=s.replace('    # Precompute static interior','''    breath_prior = v_grid[...,0].detach().clone()
    trace_prior = (B_train @ t_grid[:,0]).detach()
    trace_prior -= trace_prior.mean()

    # Precompute static interior''')
s=s.replace('            if it % 10 == 0:', '''            if nt >= 32:
                # Keep common-mode expansion identifiable while fitting the
                # remaining, unconstrained hysteretic and cardiac components.
                lead = (v_grid[...,0] - breath_prior).square().mean()
                temporal = (w_all[:,0]-trace_prior).square().mean()
                loss = loss + .24*lead + .002*temporal

            if it % 10 == 0:''')
s=s.replace('0.0012\n','0.00035\n').replace('0.0014 * d2t','0.00055 * d2t').replace('0.0080}', '0.0040}').replace('0.0076, 0.030','0.0040, 0.024')
s=s.replace("v_mm = rows", "v_world = rows").replace("@ v_mm", "@ v_world")
Path('../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/solution/solve.sh').write_text(s)
