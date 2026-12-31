from pathlib import Path
root=Path(__file__).resolve().parents[1]
tests=root.parents[1]/'tasks'/root.name/'tests'
p=tests/'phantom_gen.py'
s=p.read_text()
s=s.replace('    pv_sigma = cfg', '    bg = np.clip(I_bg + bg_blob, 0.01, 0.15)\n    pv_sigma = cfg')
s=s.replace('            bg = np.clip(I_bg + bg_blob, 0.01, 0.15)\n','')
s=s.replace('            r = np.hypot(rx / ellip, ry * ellip)\n            ang = np.arctan2(ry, rx)','''            # The wall harmonic terms are bounded. Only evaluate angular
            # functions where an LV mask can be nonzero.
            r = np.hypot(rx / ellip, ry * ellip)
            inside = r <= r_endo + w_local_base * (1.06 + abs(wall_asym))
            ang = np.arctan2(ry[inside], rx[inside])''')
s=s.replace('            m_lv_b = (r < r_endo_eff).astype(np.float64)\n            m_lv_e = (r < r_epi).astype(np.float64)', '''            m_lv_b = np.zeros_like(r)
            m_lv_e = np.zeros_like(r)
            m_lv_b[inside] = r[inside] < r_endo_eff
            m_lv_e[inside] = r[inside] < r_epi''').replace('(r >= r_epi)', '(m_lv_e == 0)')
s=s.replace('np.angle(np.exp(1j * (ang - pap_a1 - pap_drift * zn)))','(ang - pap_a1 - pap_drift * zn + np.pi) % (2*np.pi) - np.pi').replace('np.angle(np.exp(1j * (ang - pap_a2 + pap_drift * zn)))','(ang - pap_a2 + pap_drift * zn + np.pi) % (2*np.pi) - np.pi')
p.write_text(s)
