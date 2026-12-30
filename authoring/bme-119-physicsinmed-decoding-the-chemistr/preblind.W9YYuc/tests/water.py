"""Fixed 25 C water environment. Adapted 2026-12-30, LGPL-3.0-only."""
from pathlib import Path
import re
import tomllib
import numpy as np
from scipy.interpolate import interp1d
from rates import KMatrices, GVector, StateLayout, ge_to_kr, radiolytic_rates

ROOT = Path(__file__).parent
LABELS = ('O2', 'H2O2', 'H3O_plus', 'OH_minus', 'O2_minus', 'HO2', 'OH_r',
          'e_aq', 'H_r', 'H2', 'HO2_minus', 'O_minus', 'O3_minus', 'O3', 'HO3', 'H2O')
N = len(LABELS)-1
STATE = StateLayout(np.array([np.polynomial.polynomial.polyval(
    25., [55.50, 6.075e-3, 4.110e-4, 1.496e-6, 2.619e-9])]))

def initial(oxygen, ph):
    y = np.zeros(N)
    y[:4] = oxygen, 0., 10.**(6-ph), 10.**(ph-8)
    return y

def side(text):
    indices = []
    for term in text.split('+'):
        count, label = re.fullmatch(r'(\d*)\s*(\w+)', term.strip()).groups()
        indices.extend([LABELS.index(label)] * int(count or 1))
    return indices

def make_kreaction_matrix():
    reactions = tomllib.loads((ROOT/'water.toml').read_text())['reactions']
    rows = []
    for r in reactions['acid_base'] + reactions['equilibrium']:
        a,b = map(side, r['reaction'].split('<->'))
        rows.extend([(a,b,r['k_forward']), (b,a,r['k_backward'])])
    for r in reactions['k_reaction']:
        a,b = map(side, r['reaction'].split('->'))
        rows.append((a,b,r['k_value'] / (len(a) if len(set(a)) == 1 else 1)))
    n_species, n_kr = len(LABELS), len(rows)
    max_reactants = max(len(a) for a,b,k in rows)
    k_values = np.zeros(n_kr, dtype=np.float64)
    reactant_index = np.full([n_kr, max_reactants], fill_value=n_species, dtype=np.intp)
    stoichiometry = np.zeros([n_species, n_kr], dtype=np.float64)
    negative_products = np.zeros([n_species, n_kr], dtype=np.bool_)
    for i,(a,b,k) in enumerate(rows):
        k_values[i] = k
        reactant_index[i,:len(a)] = a
        for reactant in a:
            if reactant < N:
                stoichiometry[reactant,i] -= 1
        for product in b:
            if product < N:
                stoichiometry[product,i] += 1
    return KMatrices(k_values,reactant_index,stoichiometry,negative_products)

K = make_kreaction_matrix()
S = K.stoichiometry[:N]
# Three gross turnover channels, in the order specified in the contract.
PATHS = np.stack([np.maximum(-S[0],0),
                  ((S[1]<0) & ((S[7]<0)|(S[6]<0))).astype(float),
                  ((S[1]>0) & (S[6]==-2)).astype(float)])
_data = np.loadtxt(ROOT/'yields.csv', delimiter=',', skiprows=1)
_interp = interp1d(_data[:,0], _data[:,1:], kind='quadratic', axis=0, bounds_error=True)
_products = np.eye(N)[:,[7,8,6,9,1,2]]

def _scale_factor(dose_rate):
    if dose_rate is None:
        return 1.0
    return 0.97207704 * np.power(dose_rate, -0.10972)

def source(let, rate):
    """Radiolytic input to the dynamic species in micromolar per second."""
    if rate == 0:
        return np.zeros(N)
    g = _interp(let)
    g[-1] = g[0]
    gvec = GVector(ge_to_kr(g * _scale_factor(rate)), _products)
    return 1e6 * (gvec.stoichiometry @ radiolytic_rates(rate, gvec))
