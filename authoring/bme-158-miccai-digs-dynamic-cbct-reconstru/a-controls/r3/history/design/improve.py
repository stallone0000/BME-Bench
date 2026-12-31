from pathlib import Path
s=Path('fit3.py').read_text()
s=s.replace('193, 29, 4','202, 33, 4').replace('.12*bend + .045','.17*bend + .024').replace('.28*torch.gradient','.20*torch.gradient').replace('.006, .022','.005, .021')
i=s.index('    for it in range(steps):')
j=s.index('        sc = scale_raw.exp()',i)
k=s.index('        outputs = []',j)
block=s[s.index('            time = basis',j):k]
block='\n'.join(line[4:] for line in block.splitlines())
s=s[:i]+'''    # Capture only the fixed-size, differentiable material transform.
    # Each view still uses the native renderer and its backward pass.
    def transport(xyz, density_raw, scale_raw, rot_raw, v_grid, t_grid, ids):
        disp, derivative = ffd.forward_basis(xyz, v_grid)
        dn = density_raw.exp()
'''+block+'''
        return moved, opacity, scale_raw.exp(), F.normalize(rot_raw, dim=-1), K, reg

    batches = torch.as_tensor(order[:steps*batch], device=dev).reshape(steps, batch)
    move = torch.cuda.make_graphed_callables(transport, (*params, batches[0]))
'''+s[i:j]+'''        if it < warm:
            sc = scale_raw.exp()
            dn = density_raw.exp()
            rt = F.normalize(rot_raw, dim=-1)
            reg = 0.
        else:
            moved, opacity, sc, rt, K, reg = move(*params, batches[it])
'''+s[k:]
s=s.replace('projs_train[ids]', 'projs_train[batches[it]]')
Path('fit.py').write_text(s)
