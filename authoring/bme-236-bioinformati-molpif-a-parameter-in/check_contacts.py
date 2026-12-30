"""Private regression for the documented kernel, reconstruction and R loss."""
from pathlib import Path
import numpy as np
from core.models.model import ScoreModel
from score import score
from grade import POOLED, REGIME, PER_BATCH, SEEDS

contract = Path('/workspace/CONTRACT.md').read_text()
assert f'12 groups of {PER_BATCH * len(SEEDS)} cases' in contract
assert len(set(SEEDS)) == len(SEEDS)
for name, pooled, group in zip(('Coordinate X', 'Type Y', 'Bond B', 'Contact R'), POOLED, REGIME, strict=True):
    assert f'| {name} | {pooled} | {group} |' in contract.splitlines(), name
print('All eight limits match the grader')
lines = [line for line in contract.splitlines() if line.startswith('* R[i,p]')]
assert len(lines) == 1 and 'exp(−0.5 (d−3.5)²)' in lines[0]

# Inject an identity assignment and a specified pose posterior. This isolates
# the contact calculation from the observation model and the search algorithm.
p = np.array([.30, .40, .30])
q = np.array([0]*5 + [2]*3)
graph = np.array([[0,1,0],[1,0,1],[0,1,0]])
xyz = np.zeros((3,3,3))
xyz[:,0,0] = [0., .5, 1.5]
xyz[:,1,0] = -1.5
xyz[:,2,0] = -.5
case = dict(xyz=xyz, pocket=np.array([[-3.5,0.,0.]]), graph=graph,
            obs=np.zeros((2,3)), kinds=np.array([1,1,5]))
ref = p[:,None,None]*np.eye(2), graph[:2,:2].astype(float)

class Probe(ScoreModel):
    def interdependency_modeling(self, case):
        return ref

    def sample(self, case, contacts, mass, bonds):
        d = np.linalg.norm(case['xyz'][:,:,None] - case['pocket'], axis=-1)
        expected = np.exp(-.5*(d-3.5)**2)
        np.testing.assert_allclose(contacts, expected, rtol=2e-14, atol=0)
        print('Maximum tensor discrepancy', np.max(abs(contacts-expected)))
        return q, np.tile(np.arange(2), (8,1))

def loss(center):
    r = np.exp(-.5*(np.array([3.5,4.,5.])-center)**2)
    return (r[q].mean()-p@r)**2 / (p@(r-p@r)**2)

model = Probe()
out = model.reconstruct(case)
observed = score(case, out, ref)[3]
np.testing.assert_allclose(observed, loss(3.5), rtol=1e-11, atol=0)
assert observed < .01515 < .01875 < loss(4.)
print('Graded R', observed, 'direct R', loss(3.5), 'old formula R', loss(4.))
case['pocket'] = np.array([[-3.5,0.,0.],[0.,2.,3.],[0.,0.,0.],[5.,-4.,8.]])
model.reconstruct(case)
