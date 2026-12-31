from pathlib import Path
p=Path('tests/verifier.py')
s=p.read_text().replace('import argparse','import hashlib\nimport argparse').replace('from codec import RVQ','from losses import get_time_loss, get_frequency_domain_loss\nfrom codec import RVQ')
s=s.replace('    hamming_win: torch.Tensor,\n','').replace('                hamming_win = torch.hamming_window(512, periodic=True, dtype=torch.float32)\n','').replace('rvq_decoder, hamming_win)','rvq_decoder)')
s=s[:s.index('    mae_p = float')] + '''    with torch.no_grad():
        pred, target = torch.from_numpy(P), torch.from_numpy(Y)
        mae_p = get_time_loss(pred, target).item()
        mae_f = get_frequency_domain_loss(pred, target)[0].item()

''' + s[s.index('    # Normalized differential'):]
s=s.replace('                scored_suite = generator.generate_scored_suite()\n                boundary_suite = generator.generate_boundary_suite()\n','').replace('            # 3. Main worker','            scored_suite = generator.generate_scored_suite()\n            boundary_suite = generator.generate_boundary_suite()\n            # 3. Main worker')
s=s.replace('                                    "metrics":','                                    "sha256": hashlib.sha256(z_val.tobytes()+w_val.tobytes()).hexdigest(),\n                                    "metrics":')
for var,ind in [('s_resp',16),('r_after',20),('r_fresh',24)]:
 k=' '*ind+var+' = '
 pos=s.index('\n',s.index(k))+1
 s=s[:pos]+' '*ind+f'max_call_sec = max(max_call_sec, {var}.get("wall_with_startup", 0.0))\n'+' '*ind+f'max_rss_mib = max(max_rss_mib, {var}.get("rss_kib", 0) / 1024.0)\n'+s[pos:]
s=s.replace('                        # Contract early-exit when time budget is tight and pooled impossibility is already proven\n                        elapsed_total = time.perf_counter() - t_suite0\n                        if elapsed_total > 0.0:', '                        # A partial sum can only increase.\n                        if len(completed_regime_means) < len(scored_suite):')
p.write_text(s)
