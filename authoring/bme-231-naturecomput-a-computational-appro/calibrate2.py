from pathlib import Path
import re
p=Path(__file__).resolve().parent
s=(p/'calibrate2.log').read_text().split('[[',1)[1].split(']]')[0]
rows=[float(v) for v in re.findall(r'0\.\d+',s)]
assert len(rows)==20
caps=[[round(v/.804,3) for v in rows[i:i+5]] for i in range(0,20,5)]+[[round(sum(rows[i::5])/4/.818,3) for i in range(5)]]
print(caps)
exec((p/'limits2.py').read_text().replace('caps=[[','unused=[['))
