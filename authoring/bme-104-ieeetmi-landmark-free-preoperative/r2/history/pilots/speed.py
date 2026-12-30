from pathlib import Path
p=Path('tasks')/Path(__file__).resolve().parents[1].name/'solution/fit.py'
s=p.read_text().replace('def equations(','''@njit
def linearize(vid,bc,n,B):
    # Avoid materializing a pixels by 3 by 3 by modes tensor.
    J = np.zeros((len(vid),B.shape[2]))
    for i in range(len(vid)):
        for j in range(3):
            for k in range(3):
                scale = bc[i,j]*n[i,k]
                for m in range(B.shape[2]):
                    J[i,m] += scale*B[vid[i,j],k,m]
    return J


def equations(''').replace("np.einsum('ij,ik,ijkm->im',bc,normal@r,B[faces])","linearize(faces,bc,normal@r,B)")
s=s.replace('range(20)','range(13)').replace('it>=14','it>=11').replace('it/7','it/4').replace('it/10','it/6').replace('0,7-it','0,4-it').replace('it>=10','it>=6').replace('it>=9','it>=5').replace('it>=12','it>=8')
s=s.replace('    # Differentiate the projected', '''    if it<5:
        rhs[7:] -= prior[7:]*np.r_[c,drift]
        return H+np.diag(prior+.0001),rhs
    # Differentiate the projected''')
p.write_text(s)
