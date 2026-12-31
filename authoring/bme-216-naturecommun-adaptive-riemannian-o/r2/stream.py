from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
g=(here/'prestream.py').read_text()
g=g.replace('60-pair schedule: 5 blocks x 12','120-pair schedule: 5 blocks x 24').replace('        perm = rng.permutation(len(size_pool))\n        for idx in range(12):','        for idx in range(24):\n            if idx % len(size_pool) == 0:\n                perm = rng.permutation(len(size_pool))').replace('perm[idx]','perm[idx % len(size_pool)]')
g=g.replace('== 60)','== 120)').replace('}/60,','}/120,').replace('if len(block_metrics[b]) == 12:', 'if len(block_metrics[b]) == 24:')
g=g.replace('pair 30 in Block 3, pair 55 in Block 5','one each in blocks 3 and 5').replace('replay_ids = [30, 55]', 'replay_ids = [61, 105]')
g=g.replace('                off = engine.rectify(field.clone(), tracks.clone(), cur_spacing, scale)','''                n = {4:8,2:12,1:16}[scale]*D
                packet = tracks[:,:n].clone(memory_format=torch.contiguous_format)
                off = engine.rectify(field.clone(), packet, cur_spacing, scale)''')
g=g.replace('    v_final = v_final.detach().clone()\n\n    face_max_v','\n    face_max_v')
g=g.replace('        freq', '        freq')
g=g.replace('    engine.set_iterations([14, 16, 22])','''    engine.set_iterations([14, 16, 22])
    # The measurement instance is private. A callback on the solver's module
    # must never acquire the service's image tensors through a forward hook.
    meter = cls(kernel_size=[3,5,5], smooth_dr=SMOOTH_DR)
    meter.set_scales([4,2,1])
    meter.set_iterations([14,16,22])''')
g=g.replace('        engine.set_current_scale_and_iterations(scale, count)\n        cur_spacing', '        engine.set_current_scale_and_iterations(scale, count)\n        meter.set_current_scale_and_iterations(scale, count)\n        cur_spacing').replace('grad = ref_observe(engine,','grad = ref_observe(meter,')
g=g.replace('    loss = engine(warped, pair[:1])','    loss = engine.forward(warped, pair[:1])')
g=g.replace('    # Reverse-order fresh-instance replay','    # Reverse-order fresh-instance replay')
(t/'tests/hidden_grader.py').write_text(g)
s=(here/'proj.ext').read_text()
s=s[:s.index('        if scale < 4:')]+s[s.index('        p, raw'):]
s=s.replace('        q = p.clone()\n        q[:,2] = raw[:,2]\n','')
s=s.replace('        q[:,2:] = p[:,2:]+zfit','        q = p.clone()\n        q[:,2:] += zfit')
s=s.replace('        if scale==4 and index < 5:', '        if scale==4 and index < 5:')
(t/'solution/extension').write_text(s)
b=here.parent/'a-controls/strong_competent_baseline'
s=b.read_text()
if '        if scale < 4:' in s:
    b.write_text(s[:s.index('        if scale < 4:')]+s[s.index('        p, raw'):])
