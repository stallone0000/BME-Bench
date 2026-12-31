from pathlib import Path
r=Path(__file__).resolve().parent
task=r.parents[2]/'tasks'/r.parent.name
for path in [task/'tests/verify.py',r/'validation-tests/verify.py']:
    s=path.read_text()
    start=s.index('            for b_idx, batch_items')
    end=s.index('                B = len(movies)',start)
    s=s[:start]+'''            def prepare(items):
                movies = [
                    generate_movie(np.random.default_rng(seed), spec, spacing, cut)
                    for spacing, cut, seed in items
                ]
                return movies, _pack_batch_npz([m["record"] for m in movies])

            pending = prepare(batches[0])
            for b_idx in range(len(batches)):
                movies, pkt = pending
'''+s[end:]
    s=s.replace('                pkt = _pack_batch_npz(records)\n','')
    s=s.replace('                proc.stdin.flush()','''                proc.stdin.flush()

                # Render the next independent batch on the verifier CPU while
                # the worker predicts. Do not send it until this reply is scored.
                pending = prepare(batches[b_idx+1]) if b_idx+1 < len(batches) else None''')
    s=s.replace('Unwrap roughly by rotating by +0.35','Unwrap roughly by rotating by +0.40')
    path.write_text(s)
