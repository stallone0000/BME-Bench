from pathlib import Path
import hashlib,re
v=Path('tests/verify_bme216.py')
s=v.read_text()
s=re.sub('EXPECTED_SENSOR_SHA256 = ".*?"','EXPECTED_SENSOR_SHA256 = "'+hashlib.sha256(Path('environment/sensor.py').read_bytes()).hexdigest()+'"',s)
s=s.replace('import inspect','import ast')
s=s.replace('def generate_pair(',Path(__file__).with_name('inject').read_text()+'def generate_pair(')
s=s.replace('    shape = spec.shapes[pair_idx]', '    shape = spec.shapes[pair_idx % 4]').replace('    seed: int,','    seed: int,\n    regime: int,')
s=s.replace('    I_mov = _eval_tissue_channels((P_idx * S).float(), tparams)','''    offsets, tracks = acquisition(t_true, regime, gen)
    I_mov = torch.stack([
        _eval_tissue_channels(((P_idx - F.pad(offsets[c], (0,1))[:,None,None]) * S).float(), tparams)[c]
        for c in range(2)
    ])''').replace('contiguous(), t_true, spacing','contiguous(), t_true, spacing, tracks, offsets')
s=s.replace('    t_true_f64: torch.Tensor,','    t_true_f64: torch.Tensor,\n    fitted, offsets,')
s=s.replace('    err_sorted, _ = torch.sort(err)','''    def raw(w, drift):
        z = torch.arange(D, device=w.device)[:,None,None] + w[...,2]
        z = z[sl].clamp(0, D-1)
        i = z.long().clamp_max(D-2)
        xy = torch.lerp(drift[:,i], drift[:,i+1], (z-i)[None,...,None])
        return w[sl][None] + F.pad(xy, (0,1))
    delta = (raw(u, fitted.double()) - raw(t, offsets.double())) * S
    err_sorted, _ = torch.sort(delta.norm(dim=-1).flatten())
    F_val = float(((fitted.double()-offsets.double())*S[:2]).norm(dim=-1).mean())''').replace('"E": E_val','"E": E_val, "F": F_val')
s=s.replace('    check_readonly: bool = False,','    tracks, check_readonly: bool = True,').replace('    u = None\n','    u = None\n    from sensor import rectify_scan\n')
s=s.replace('        sub_pair = _ref_pyramid(pair, scale)\n        Ds, Hs, Ws = sub_pair.shape[2:]','        Ds, Hs, Ws = [1+(n-1)//scale for n in pair.shape[2:]]')
s=s.replace('        base = _ref_lattice(u)','''        fit = pair.new_zeros(2, pair.shape[2], 2)
        if hasattr(engine, "rectify"):
            ur, tr = u.clone(), tracks.clone()
            ev_start.record()
            with torch.no_grad():
                b = engine.rectify(ur, tr, sp_s, scale)
            ev_end.record()
            torch.cuda.synchronize()
            gpu_ms += float(ev_start.elapsed_time(ev_end))
            if not torch.equal(ur, u) or not torch.equal(tr, tracks):
                raise ValueError("rectify mutated arguments")
            if (type(b) is not torch.Tensor or b.shape != fit.shape or b.dtype != fit.dtype
                    or b.device != device or not bool((b.abs() <= 4).all())):
                raise ValueError("invalid detector offsets")
            fit = b.detach().clone()
        sub_pair = _ref_pyramid(rectify_scan(pair, fit), scale)
        base = _ref_lattice(u)''')
s=s.replace('errors, gpu_ms\n','errors, gpu_ms, fit\n').replace('u_id, v_id, id_errs, _ =','u_id, v_id, id_errs, _, id_fit =').replace('device, check_readonly=True','device, vol.new_empty(2,0,6)').replace('nxt = nxt_raw.detach()','nxt = nxt_raw.detach().clone()').replace('v = v_raw.detach()','v = v_raw.detach().clone()')
s=s.replace('if f"def {fn_name}(" in src_after:', 'if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name\n                   for node in ast.parse(reg_bytes).body[-1].body if node.lineno > 80):')
i=s.index('        for fn_name in')
j=s.index('        test_eng =',i)
s=s[:i]+'''        source_tree = ast.parse(reg_bytes)
        for cls in source_tree.body:
            if isinstance(cls, ast.ClassDef) and cls.name == "LiteLNCCLoss":
                for node in cls.body:
                    if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and node.lineno > reg_bytes[:EXPECTED_REG_PREFIX_LEN].count(b"\\n")+1
                            and node.name in ("__init__", "set_scales", "set_iterations",
                                              "set_current_scale_and_iterations", "get_image_padding", "forward")):
                        forbidden_redefs.append(node.name)

'''+s[j:]
s=s.replace('        src_after = open(reg_path, "rb").read()[EXPECTED_REG_PREFIX_LEN:].decode("utf-8", errors="replace")\n','')
s=s.replace('    for r_idx, spec in enumerate(REGIME_SPECS):','    for r_idx, spec in enumerate(REGIME_SPECS):\n        limits = REGIME_LIMITS[r_idx]')
s=s.replace('range(4):\n            seed = 216000','range(8):\n            seed = 4216000').replace('pair, t_true, spacing = generate_pair(spec, p_idx, seed, device)','pair, t_true, spacing, tracks, offsets = generate_pair(spec, p_idx, seed, r_idx, device)')
s=s.replace('u, v, p_errs, gpu_ms =','u, v, p_errs, gpu_ms, fit =').replace('device, check_readonly=(r_idx == 0 and p_idx == 0)','device, tracks').replace('                p_errs = [f"exception:', '                fit = torch.zeros_like(offsets)\n                p_errs = [f"exception:')
s=s.replace('compute_metrics(u, v, t_true, spacing)','compute_metrics(u, v, t_true, fit, offsets, spacing)').replace('t_true.cpu()))','tracks.cpu(), fit.cpu()))').replace('v_orig_cpu, _ in reversed','v_orig_cpu, tr, prev_fit in reversed').replace('u2, v2, errs2, _ =','u2, v2, errs2, _, fit2 =').replace('pair_cpu.to(device), spacing, device)','pair_cpu.to(device), spacing, device, tr.to(device))')
s=s.replace('            ok_pair =','            df = float((fit2.cpu() - prev_fit).abs().max().item())\n            ok_pair = (df <= 1e-5) and').replace('{"max_du": du','{"max_df": df, "max_du": du')
s=s.replace('REGIME_LIMITS[k]', 'limits[k]').replace('for k in REGIME_LIMITS','for k in limits').replace('"D", "E")','"D", "E", "F")').replace('"E": 99.0','"E": 99.0, "F": 99.0').replace(' hard_err='," F={rm['F']:.6f} hard_err=")
i=s.index('POOLED_LIMITS ='); j=s.index('FACE_LIMIT =')
s=s[:i]+'''POOLED_LIMITS = dict(zip("ABCDEF", [.023,.05,.027,.048,.0016,.015]))
REGIME_LIMITS = [POOLED_LIMITS]*5

'''+s[j:]
i=s.index('    RegimeSpec(');j=s.index('# Clean reference')
parts=s[i:j].split('    RegimeSpec(')
s=s[:i]+''.join('    RegimeSpec('+parts[k].split('\n)')[0] for k in [2,6,4,8,12])+')\n\n'+s[j:]
s=re.sub('name="R\\d\\d_',lambda m:m.group(),s)
for i,k in enumerate([2,6,4,8,12],1):
 s=s.replace(f'name="R{k:02d}_',f'name="R{i:02d}_')
s=s.replace('12 Adversarial Physical/Clinical Regimes x 4 Pairs = 48 Pairs','5 acquisition regimes x 8 pairs').replace('12 Regimes','5 Regimes').replace('12_regime','5_regime').replace('Zero-Gradient Identity','Identical Frames').replace('zero_gradient_identity','identical_frames')
s=s.replace('    saved_for_det: List[Tuple[int, int, torch.Tensor, torch.Tensor, Tuple[float, float, float], torch.Tensor, torch.Tensor]] = []','    saved_for_det = []')
s=s.replace('    tracks, check_readonly: bool = True,\n) -> Tuple[torch.Tensor, torch.Tensor, List[str], float]:','    tracks, check_readonly: bool = True,\n):').replace('gpu_ms).','gpu_ms, fit).')
s=s.replace('    regime: int,\n    device: torch.device,\n) -> Tuple[torch.Tensor, torch.Tensor, Tuple[float, float, float]]:', '    regime: int,\n    device: torch.device,\n):')
v.write_text(s)
