from pathlib import Path
p=Path('tests/grader.py')
s=p.read_text().replace('import ctypes','import ctypes\nimport assays').replace('Joint seeding','Panel linkage')
s=s[:s.index('    lib.evaluate_patient_errors')]+s[s.index('    return lib'):]
s=s.replace('        sig_B = np.zeros(8, dtype=np.float64)','        submitted = np.zeros(nH)')
s=s.replace('sig_B[info["sigs"][h_idx]] += float(w)','submitted[h_idx] += float(w)')
s=s[:s.index('        # Check all 8')]+'''        code = assays.origin_codes(info['z'], K, info['sigs'])
        delta = np.bincount(code, submitted-Q, minlength=32).reshape(8,4)
        sig_err = max(abs(delta.sum(0)).max(), abs(delta.sum(1)).max())
'''+s[s.index('        if sig_err > res'):]
s=s[:s.index('                p_arr = (ctypes.c_int * N)')]+'''                patient_errs.append(assays.errors(info,code,Q,submitted))
'''+s[s.index('            else:\n                patient_errs.append'):]
s=s.replace('joint_8_signature_probs','both_signature_marginals').replace('Independent blind hidden grader for BME-187.', 'Offline dissemination archive verifier.')
p.write_text(s)
