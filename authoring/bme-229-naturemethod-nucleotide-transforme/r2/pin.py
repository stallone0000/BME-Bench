from header import *
p=t/'tests/hidden_regimes.py'
p.write_text(p.read_text().replace('OFFSET = 0','OFFSET = 809000'))
set_limits([[.158,.101,.045,.109,.131,.156],[.174,.110,.049,.121,.141,.174]])
