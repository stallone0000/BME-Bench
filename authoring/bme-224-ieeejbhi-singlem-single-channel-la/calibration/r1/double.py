from pathlib import Path
import hashlib,re,textwrap
prev=Path(__file__).parent/'results/r1/prelim3'
p=Path('environment/CONTRACT.md')
s=(prev/'CONTRACT.md').read_text().replace('Before one shuffled quality batch of 192','Before two independently shuffled quality batches of 192 each').replace('1, 3, 4, 4, 4','1, 4, 4').replace('The first two four-row','The two four-row').replace('only to the 192-row batch','to the 384 quality rows combined').replace('32 traces each','64 traces each').replace('0.680 | 1.400 | 0.112','0.680 | 1.400 | 0.108').replace('0.121 | 0.122','0.121 | 0.120')
p.write_text(s)
b=p.read_bytes()
p=Path('tests/grade.py')
s=(prev/p).read_text().replace("'H': 1.4, 'L': 0.112","'H': 1.4, 'L': 0.108").replace("'R0': 0.121, 'R48': 0.122","'R0': 0.121, 'R48': 0.12")
s=re.sub('"CONTRACT.md": .*',f'"CONTRACT.md": ({len(b)}, "{hashlib.sha256(b).hexdigest()}"),',s)
s=s.replace('    suite_192 = make_quality_suite_192()', '''    seeds = (11357611, 365564680986871)
    suites = [make_quality_suite_192(seed) for seed in seeds]
    suite = {key: np.concatenate([part[key] for part in suites])
             for key in ("observed", "x_shuffled", "regime_ids_shuffled")}''')
s=s.replace('suite_192[','suite[').replace('small_edge["perm_4"]','small_edge["edge_4"]')
s=''.join(line for line in s.splitlines(True) if 'small_3' not in line and 'q_edge_4' not in line and 'edge_4=' not in line)
s=s.replace('    q192_tel = telemetry["quality_192"]','    q192_tel = telemetry[f"quality_{i}"]').replace('"pack_192_cuda_receive_and_hooks",','f"pack_{i}_cuda_receive_and_hooks",')
start=s.index('    q192_tel =')
end=s.index('    res = telemetry',start)
s=s[:start]+'    for i in range(2):\n'+textwrap.indent(s[start:end],'    ')+s[end:]
s=s.replace('wf_192','wf').replace('sq_192','sq').replace('pooled_192_metrics','pooled_384_metrics').replace('wire_format_192','wire_format_384').replace('cand_out["q_192"]','cand_out["q_all"]').replace('"q_192" in cand_out','"q_all" in cand_out')
p.write_text(s)
p=Path('tests/candidate_exec.py')
s=(prev/p).read_text()
s=''.join(line for line in s.splitlines(True) if 'small_3' not in line and 'q_edge_4' not in line)
s=s.replace('        # Stage 3: Main shuffled 192-row quality batch\n        telemetry["quality_192"] = run_pack_case(data["x_shuffled"], "q_192")','''        # Separate acquisition batches with independent hard budgets.
        for i, batch in enumerate(np.split(data["x_shuffled"], 2)):
            telemetry[f"quality_{i}"] = run_pack_case(batch, f"q_{i}")
        if all(f"q_{i}" in out_arrays for i in range(2)):
            out_arrays["q_all"] = np.concatenate([out_arrays.pop(f"q_{i}") for i in range(2)])''')
p.write_text(s)
p=Path('tests/workloads.py')
s=(prev/p).read_text()
s=s[:s.index('    small_3 =')] + s[s.index('    perm_idx ='):]
s=''.join(line for line in s.splitlines(True) if 'small_3' not in line and '"perm_4"' not in line)
p.write_text(s)
