from pathlib import Path
p=Path('staged_tests/run_verifier.py')
s=p.read_text()
a=s.index('                half_fan = bool(')
b=s.index('                for metric in LIMITS_SCAN:',a)
flags=s[a:b].replace('                protocol_flags.append((half_fan, short_arc))\n','')
s=s[:a]+'                protocol_flags.append((half_fan, short_arc))\n'+s[b:]
s=s.replace('                # 1. Live PanelStream',flags+'\n                # 1. Live PanelStream')
s=s.replace('preview_peak5 <= LIMITS_SCAN["preview_peak5"]','preview_peak5 <= scan_limit("preview_peak5", half_fan, short_arc)')
assert s.count('scan_limit(')==4 and 'LIMITS_SCAN["preview_peak5"]' not in s
compile(s,'verifier','exec')
p.write_text(s)
