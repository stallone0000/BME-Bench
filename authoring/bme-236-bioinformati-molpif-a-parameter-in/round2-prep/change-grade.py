from pathlib import Path
p=Path('grade.py')
s=p.read_text().replace('if err_mass >','if not score_quant and err_mass >').replace('if err_bonds >','if not score_quant and err_bonds >')
s=s.replace('    if not np.issubdtype(poses', '''    # Conservation in expectation, including trajectory totals and graph size.
    weight = mass.sum(2)[:,0]
    if max(abs(weight.sum()-1), np.max(abs(mass.sum(2)-weight[:,None])),
           np.max(abs(mass.sum(1)-weight[:,None])),np.max(abs(bonds-bonds.T)),
           np.max(abs(bonds.diagonal())),abs(bonds.sum()-case['graph'][:N,:N].sum()),
           np.max(abs(bonds.sum(1)-mass.sum(0)@case['graph'][:N,:N].sum(1)))) > 2e-6:
        return False, "occupancy or graph conservation failed", None

    if not np.issubdtype(poses''')
start=s.index('    errs = {')
end=s.index('    return True, None, errs',start)
s=s[:start]+'''    dense_X = np.einsum('hia,had->id', mass,x3)
    dense_R = np.einsum('hia,hap->ip', mass,R_tbl)
    dense_Y = mass.sum(0) @ Y_tbl
    dense_F = np.einsum('hia,ak,heap->ikep', mass,Y_tbl,J_free)
    # F includes a trajectory and identity audit alongside the integrated event.
    var_joint = np.sum(ref_mass*(1.-ref_mass))
    def loss(avg,dense,target,var,floor,extra=0.):
        return float(np.sqrt((np.sum((avg-target)**2) + 3*np.sum((dense-target)**2)
                              + extra)/max(var,N*floor)))
    y_loss = np.sum(dirichlet_kl_rows(avg_Y, mu_Y)) + 3*np.sum(dirichlet_kl_rows(dense_Y,mu_Y))
    errs = {
        'X':loss(avg_X,dense_X,mu_X,var_X,.04),
        'Y':float(np.sqrt(max(0.,y_loss)/max(var_Y,.1*N))),
        'B':loss(avg_B,bonds,mu_B,var_B,.025),
        'R':loss(avg_R,dense_R,mu_R,var_R,.015),
        'F':loss(avg_F,dense_F,mu_F,var_F+.05*var_joint,.003,
                 .15*np.sum((mass-ref_mass)**2)),
        'err_mass':err_mass,'err_bonds':err_bonds,
    }
'''+s[end:]
s=s.replace('seed=2026123001','seed=784193').replace('768','1280').replace('3072) into','5120) into').replace('[c for _, _, c in shuffled_items]','[c for _, _, c, _ in shuffled_items]').replace('(cname, reg, cdata)', '(cname, reg, cdata, clean)').replace('compute_exact_reference(lib, cdata)','compute_exact_reference(lib, dict(cdata,obs=clean[0],simplex=clean[1]))')
s=s.replace('CEILINGS_REGIME[k]','CEILINGS_REGIME[r][k]').replace('CEILINGS_REGIME = dict','CEILINGS_REGIME = [dict').replace('F=0.01977)','F=0.01977)]*4')
s=s.replace('wall_main = float(m_data["wall_sec"])','wall_main = m_wall_outer').replace('r_data, r_err, _ =','r_data, r_err, r_wall_outer =').replace('wall_rep = float(r_data["wall_sec"])','wall_rep = r_wall_outer')
p.write_text(s)
