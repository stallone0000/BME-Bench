import sys
from pathlib import Path
t=Path(sys.argv[1])/'tests'
p=t/'b_grader.py'
s=p.read_text()
s=s.replace('                    return orig(*args, **kwargs)','''                    if fn_name not in ("register_recurrence", "evaluate_tumor_model"):
                        return orig(*args, **kwargs)
                    required = (("affine_pre_to_post_mm",) if fn_name == "register_recurrence"
                                else ("create_standard_plan", "topk_plan"))
                    before = dict(call_counts)
                    result = orig(*args, **kwargs)
                    for op in required:
                        if call_counts[op] <= before[op]:
                            raise ValueError(f"{op} not invoked by {fn_name}")
                    return result''')
s=s.replace('                reset_counts()\n                out = pipe_mod.evaluate(','''                pristine = {k: v.copy() for k,v in inp.items()}
                reset_counts()
                out = pipe_mod.evaluate(''')
s=s.replace('                hook_errs = []','''                hook_errs = []
                for key, original in pristine.items():
                    if (inp[key].flags.writeable or original.dtype != inp[key].dtype
                            or not np.array_equal(original, inp[key])):
                        hook_errs.append(f"modified input {key}")''')
s=s.replace('    # Import candidate modules cleanly before installing call observers','    # Install runtime guards before importing candidate modules.')
start=s.index('    # Guard against external processes')
end=s.index('    def reset_counts',start)
block=s[start:end]
s=s[:start]+s[end:]
s=s.replace('    import_errors = []',block+'    import_errors = []')
s=s.replace('    # Install runtime guards before importing candidate modules.', '    # Import candidate modules from the original workspace.')
s=s.replace('if idx % 8 == 0: print(cid, round(time.monotonic()-t_start,2), flush=True)','if idx == 0:\n                print("Cohort", regime, flush=True)')
p.write_text(s)
p=t/'test.sh'
p.write_text(p.read_text().replace("['/workspace','/tests']", "['/tests','/workspace']"))
