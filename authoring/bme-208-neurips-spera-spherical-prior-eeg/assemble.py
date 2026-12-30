from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]
s=(t/'easy-pool'/(a.name+'__round-0')/'tests/verify.py').read_text()
s=s[:s.index('POOLED_CEILINGS')] + '''METRICS = ("voltage", "latent", "relation", "power", "clock", "contact")
LIMITS = {key: [1.0]*6 for key in ("mobile","frontal","sparse","traction","pooled")}


''' +s[s.index('def sha256_bytes'):]
s=s[:s.index('def make_regimes')] + (a/'r1_generator.py').read_text()+s[s.index('def validate_outputs'):]
s=s[:s.index('    clk_nll =')]+s[s.index('    clk_oh ='):]
s=s.replace('        clock_nll=clk_nll,\n        contact_nll=cnt_nll,\n','')
s=s.replace('def main():',(a/'r1_driver.py').read_text()+'def main():')
s=s[:s.index('        # 3. Run')] + (a/'r1_main.py').read_text() +s[s.index('    finally:'):]
(t/'tasks'/a.name/'tests/verify.py').write_text(s)
