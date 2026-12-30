from pathlib import Path
p=Path("tests/grade.py")
s=p.read_text().replace('import hashlib','import hashlib\nfrom concurrent.futures import ThreadPoolExecutor')
s=s.replace('    worker = None','    worker = None\n    producer = None')
s=s.replace('            for reg in sim.REGIME_ORDER:\n                for pidx', '''            # Generate the next independent panel on the parent side only.
            # The inference process still receives one committed batch at a time.
            producer = ThreadPoolExecutor(max_workers=1)
            jobs = iter((r,i) for r in sim.REGIME_ORDER for i in range(sim.PANELS))
            future = producer.submit(sim.generate_panel, *next(jobs))
            for reg in sim.REGIME_ORDER:
                for pidx''').replace('                    panel = sim.generate_panel(reg, pidx)','''                    panel = future.result()
                    assert (panel["regime"],panel["panel_idx"]) == (reg,pidx)
                    next_job = next(jobs,None)
                    if next_job is not None:
                        future = producer.submit(sim.generate_panel,*next_job)''')
s=s.replace('        if clean_dir is not None:', '        if producer is not None:\n            producer.shutdown(wait=True)\n        if clean_dir is not None:')
p.write_text(s)
