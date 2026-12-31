from pathlib import Path
import hashlib
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
orig=root/'easy-pool'/(a.name+'__round-1')
t=root/'tasks'/a.name
sensor=(orig/'environment/sensor.py').read_text().split('    shift = F.pad')[0]+'''    if offsets.ndim == 3:
        offsets = F.pad(offsets[:, :, None], (0,0,0,2))
    basis = torch.cat([torch.ones_like(base[..., :1]), base[..., :2]], -1)
    xy = torch.einsum("dhwk,cdkj->cdhwj", basis, offsets)
    grid = base[None] + F.pad(xy * xy.new_tensor([2/(w-1), 2/(h-1)]), (0,1))
    aligned = F.grid_sample(pair[1, :, None], grid, padding_mode='border',
                            align_corners=True)[:, 0]
    return torch.stack((pair[0], aligned))
'''
(t/'environment/sensor.py').write_text(sensor)
g=(orig/'tests/hidden_grader.py').read_text()
def sub(x,y):
    global g
    assert x in g,x
    g=g.replace(x,y)
def section(x,y,s):
    global g
    i=g.index(x)
    g=g[:i]+s+g[g.index(y,i):]
sub('Independent blind hidden verifier','GPU service verifier')
sub('d0e8a8103a7934a1cb3cd9e29e17dbacde4eea8e3aa474d52bbbd51d311ac139',hashlib.sha256(sensor.encode()).hexdigest())
sub('import time\n','import time\nSTART = time.monotonic()\n')
sub('t_wall_start = time.monotonic()', 't_wall_start = START')
sub('rng = np.random.default_rng(20261231)','rng = np.random.default_rng(418297)')
sub('710000 + block','1820310 + block')
section('    shift = F.pad','    aligned = F.grid_sample','''    intercept, x, y = offsets[:, :, :, None, None, :].unbind(2)
    delta = intercept + x * base[..., :1] + y * base[..., 1:2]
    grid = base[None] + F.pad(delta * delta.new_tensor([2/(w-1),2/(h-1)]), (0,1))
''')
sub('q: torch.Tensor, table: torch.Tensor)', 'q: torch.Tensor, table: torch.Tensor, h: int, w: int)')
sub('table: [2, D, 2]', 'table: [2, D, 3, 2]')
section('        b0 = table[c]', '        shifted = q.clone()', '''        row = torch.lerp(table[c][z0], table[c][z1], frac[..., None])
        bxy = (row[..., 0, :] + row[..., 1, :]*(2*q[..., :1]/(w-1)-1)
               + row[..., 2, :]*(2*q[..., 1:2]/(h-1)-1))
''')
sub('q_est, a_list[-1])','q_est, a_list[2], h, w)')
sub('q_tru, b)','q_tru, b, h, w)')
sub('q_pts, b_true)','q_pts, b_true, h, w)')
sub('    b_true_f64: torch.Tensor,','    b_true_f64: torch.Tensor,\n    genuine: torch.Tensor,')
sub('    a_list = [a.detach().to(torch.float64) for a in offsets_list_f32]', '''    *a_list, confidence = [a.detach().double() for a in offsets_list_f32]
    metric_C = float((confidence - genuine.double()).square().mean())''')
sub('    # C & D:', '    # D:')
section('    det_u = torch.linalg.det(Ju)', '    eye3 = ', '')
section('    # F: scan calibration', '    return {\n        "A"', '''    # Normalize by physical bending at the sampling scale.
    curvature = sum((torch.diff(t, n=2, dim=i)*svec).square().sum(-1).mean()
                    for i in range(3))
    metric_E /= max(1e-8, float(curvature.sqrt()))

    # F: RMS over the detector footprint, at each slice and acquisition.
    # Uniform normalized detector coordinates have zero mean and E[x^2]=(W+1)/(3(W-1)).
    variance = sxy.new_tensor([1., (w+1)/(3*(w-1)), (h+1)/(3*(h-1))])
    pixel_mse = ((torch.stack(a_list) - b)*sxy).square().sum(-1) @ variance
    metric_F = float(pixel_mse.sqrt().mean())

''')
sub('table b [2, D, 2]', 'table b [2, D, 3, 2]')
sub('    return torch.tensor(b, device=device, dtype=torch.float64)', '''    # The two scanner axes have coupled focus-dependent scale and shear.
    # Galvo gain resets can occur independently of stage slips.
    base = np.zeros((2,d,3,2))
    base[:,:,0] = b
    def runout():
        phase = rng.uniform(-math.pi, math.pi, (1,2,2))
        omega = rng.uniform(.55,1.65,(1,2,2))*2*math.pi
        z = zn[:,None,None]
        return (.4*rng.normal(size=(1,2,2)) + (z-.5)*rng.normal(size=(1,2,2))
                + .6*np.sin(z*omega + phase))
    common_gain = runout()
    for c in range(2):
        slope = .65*common_gain + (.85 if block in (2,5) else .52)*runout()
        if block in (3,4,5):
            cut = int(rng.integers(d//4,3*d//4))
            slope[cut:] += rng.uniform(-.88,.88,(2,2))
        slope += rng.normal(0, .012, slope.shape)
        base[c,:,1:] = np.clip(slope,-1.85,1.85)
    return torch.tensor(base, device=device, dtype=torch.float64)''')
sub('    pad_xy = 5','    pad_xy = 12')
section('        bx = b_true', '        grid2d = ', '''        # Render raw pixels by inverting the affine map at each native plane.
        half = b_true.new_tensor([(w-1)/2,(h-1)/2])
        M = torch.eye(2,device=device,dtype=torch.float64) + b_true[c,:,1:]/half[:,None]
        raw = torch.stack((xx_2d,yy_2d),-1).double() - pad_xy
        centered = raw - half - b_true[c,:,None,None,0,:]
        ideal = torch.einsum("dhwi,dij->dhwj",centered,torch.linalg.inv(M)) + half + pad_xy
        gx,gy = (2*ideal.float()/ideal.new_tensor([wp-1,hp-1]).float()-1).unbind(-1)
''')
sub('Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:\n    """Generate', 'Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:\n    """Generate')
sub('b_true [2, D, 2] f64','b_true [2, D, 3, 2] f64, genuine mask')
sub('    high_prec = block','    labels = np.empty((2,n_beads),dtype=bool)\n    high_prec = block')
sub('        p_pts = np.stack', '''        # Partially occluded bands have asymmetric lateral sampling.
        shadow = np.abs(pz/(d-1)-rng.uniform(.2,.8)) < .16
        if rng.random() < .5:
            px[shadow] = .6*px[shadow]+rng.choice([0.,.4])*(w-1)
        else:
            py[shadow] = .6*py[shadow]+rng.choice([0.,.4])*(h-1)
        p_pts = np.stack''')
sub('        tracks_np[c, :, :3]', '''        # Merged spots and nearby false links. A weak unresolved neighbour
        # biases centroids coherently over a subvolume. Some bands switch
        # to a mostly false population even though most links globally hold.
        center = rng.uniform(.15,.85)
        band = np.abs(depth_frac-center)<.10
        propensity = .10 + .56*band + .09*(local_att<.55)
        confused = (~is_outlier) & (rng.random(n_beads)<propensity)
        directions = rng.normal(size=(n_beads,3))
        directions[band] += 2.1*rng.normal(size=3)
        directions /= np.linalg.norm(directions,axis=-1,keepdims=True)
        mag = rng.uniform(.14,.52,(n_beads,1))
        r_obs[confused] += (directions*mag*np.array([1.,1.,.68]))[confused]
        labels[c] = ~(is_outlier | confused)
        tracks_np[c, :, :3]''')
sub('    return raw_pair, tracks, t_true, b_true','    return raw_pair, tracks, t_true, b_true, torch.as_tensor(labels, device=device)')
sub('raw_pair, tracks, t_true, b_true = generate','raw_pair, tracks, t_true, b_true, genuine = generate')
sub('offs, t_true, b_true, cfg.spacing','offs, t_true, b_true, genuine, cfg.spacing')
sub('            err = check_tensor_contract(off, (2, D, 2),', '''            if type(off) is torch.Tensor and off.shape == (2,D,2):
                off = F.pad(off.unsqueeze(2), (0,0,0,2))
            err = check_tensor_contract(off, (2, D, 3, 2),''')
sub('            off = torch.zeros((2, D, 2)', '            off = torch.zeros((2, D, 3, 2)')
sub('        offsets_list.append(off.clone())', '''        if off[:,:,1:].abs().max().item() > 2.5:
            return None, None, offsets_list, ["excessive scanner gain or skew"], cuda_ms
        offsets_list.append(off.clone())''')
sub('    torch.cuda.synchronize(device)\n    cuda_ms = sum', '''    if tracks.shape[1]:
        prob = tracks.new_full(tracks.shape[:2], .5)
        if hasattr(engine, "confidence"):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.no_grad():
                prob = engine.confidence(u_final.clone(), tracks.clone(), spacing)
            end.record()
            event_pairs.append((start,end))
        err = check_tensor_contract(prob, tuple(tracks.shape[:2]), device, "confidence")
        if err or prob.min() < 0 or prob.max() > 1:
            return None,None,offsets_list,[err or "confidence outside [0,1]"],cuda_ms
        offsets_list.append(prob.detach().clone())
    torch.cuda.synchronize(device)
    cuda_ms = sum''')
sub('    v_final = v_final.detach()', '    v_final = v_final.detach().clone()')
sub('    e1.record()\n    event_pairs.append((e0, e1))\n    if tracks.shape[1]:','    e1.record()\n    event_pairs.append((e0, e1))\n    if type(v_final) is torch.Tensor:\n        v_final = v_final.detach().clone()\n    if tracks.shape[1]:')
sub('            field = nxt\n','            field = nxt.clone()\n')
sub('    loss = engine(warped, pair[:1])', '    loss = engine(warped, pair[:1])')
sub('    "low_slip": [1, 2, 4],','    "expansion": [1],')
sub('    "high_slip": [3, 5],','    "chromatic": [2],')
sub('    "strong_attenuation": [2, 5],','    "axial": [3],')
sub('    "mild_attenuation": [1, 3, 4],','    "blur": [4],')
sub('    "high_precision": [1, 2, 3],','    "combined": [5],')
for x,y in zip(['low_slip','high_slip','strong_attenuation','mild_attenuation','high_precision'],['expansion','chromatic','axial','blur','combined']):
    sub('"'+x+'"','"'+y+'"')
(t/'tests/hidden_grader.py').write_text(g)
