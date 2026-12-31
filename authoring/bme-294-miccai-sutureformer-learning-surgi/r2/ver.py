from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text().replace('Blind independent verifier','Causal replay verifier').replace('range(6)) for j in range(0, len(pkt.files), 6)','range(9)) for j in range(0, len(pkt.files), 9)')
for x in 'ab':
    k='    g_'+x+' = generate'
    s=s.replace(k, f'''    if hasattr(nav_{x}, "condition_on_wrist"):
        z_{x} = nav_{x}.condition_on_wrist(z_{x}, batch["sweeps"], batch["encoder"])
'''+k)
    k='    logits_'+x+', mag_'
    s=s.replace(k,f'''    if hasattr(nav_{x}, "observe_load"):
        z_{x} = nav_{x}.observe_load(z_{x}, batch["live"][:,0].clone(), n_pred_t>0)
'''+k)
s=s.replace('    probe_records = [','    probe_movies = [').replace('        )[0]\n        for (s, r,','        )\n        for (s, r,').replace('        pr = run_probe_subprocess(probe_records)','        pr = run_probe_subprocess([rec+(meta["live"],) for rec,meta in probe_movies])')
s=s.replace('master_seed=20261231','master_seed=714592031')
i=s.index('                # Read pred_px')
j=s.index('                for b in range(B):',i)
s=s[:i]+'''                # Receive the complete open-loop plan first. At every step,
                # withhold the next sensor measurement until the numerical
                # action and resulting position have both been committed.
                raw_gd = _read_exact(proc.stdout, B * max_pred * 2 * 4)
                guidance = np.frombuffer(raw_gd, dtype=np.float32).reshape(B,max_pred,2)
                replies = np.empty((B,max_pred,12),dtype=np.float32)
                packets = np.zeros((max_pred,B,10,4),dtype=np.float32)
                for b,meta in enumerate(metas):
                    packets[:meta["n_pred"],b] = meta["live"]
                for k in range(max_pred):
                    proc.stdin.write(packets[k].tobytes())
                    proc.stdin.flush()
                    raw = _read_exact(proc.stdout, B * 12 * 4)
                    replies[:,k] = np.frombuffer(raw, dtype=np.float32).reshape(B,12)
                pred_px, trace = replies[:,:,:2], replies[:,:,2:]

'''+s[j:]
s=s.replace(' < -1e-6',' < 0.0').replace(' > 1.0 + 1e-6',' > 1.0').replace(' > 0.05 + 1e-6',' > float(np.float32(0.05))')
s=s.replace(' < -1e-6',' < 0.0')
p.write_text(s)
