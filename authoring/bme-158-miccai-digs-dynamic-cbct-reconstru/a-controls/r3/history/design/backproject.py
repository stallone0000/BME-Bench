    """Cone-weighted backprojection with tapering at truncated edges."""
    dev = projs_clean.device
    nt,H,W = projs_clean.shape
    du,dv = scanner_cfg["dDetector"]
    dso,dsd = scanner_cfg["DSO"],scanner_cfg["DSD"]
    offsets = projs_clean.new_tensor(scanner_cfg["offDetector"])
    x = (torch.arange(W,device=dev)+.5-W/2)*du+offsets[0,:,None]
    y = (torch.arange(H,device=dev)+.5-H/2)*dv-offsets[1,:,None]
    measured = projs_clean*dsd*torch.rsqrt(dsd**2+x[:,None,:]**2+y[:,:,None]**2)
    pad = W//2
    edge = torch.linspace(0,math.pi/2,pad+1,device=dev)[1:].cos().square()
    padded = torch.cat([measured[...,:1]*edge.flip(0), measured, measured[...,-1:]*edge],-1)
    freqs = torch.fft.rfftfreq(padded.shape[-1], device=dev)
    ramp = freqs*torch.cos(.5*math.pi*freqs)**2
    filtered = torch.fft.irfft(torch.fft.rfft(padded)*ramp,n=padded.shape[-1])[...,pad:pad+W]

    off = scanner_cfg["offOrigin"]
    sv = scanner_cfg["sVoxel"]
    axes = [o + ((torch.arange(n_vox, device=dev)+.5)/n_vox-.5)*s for o,s in zip(off,sv)]
    grid = torch.stack(torch.meshgrid(*axes,indexing="ij"),dim=-1)
    clip = F.pad(grid.reshape(-1,3), (0,1), value=1) @ torch.stack([cam.full_proj_transform for cam in cams])
    depth = clip[:,:,3].clamp_min(.01)
    coords = clip[:,:,:2]/depth[...,None]
    sample = F.grid_sample(filtered[:,None], coords[:,None], align_corners=False)[:,0,0]
    weight = ((1-coords.abs().amax(-1))*min(H,W)/6).clamp(0,1)
    value = (weight*sample*(dso/depth)**2).sum(0) / weight.sum(0).clamp_min(.4*nt)
    return value.reshape(grid.shape[:-1]).clamp_min(0),grid


