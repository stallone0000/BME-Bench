"""Compile the scalar assignment and branch subset used in the residual."""
import re
from pathlib import Path
src = Path('dXdTDAE.m').read_text()
fields = sorted(set(re.findall(r'params\.(\w+)', src)))
variables = sorted(set(re.findall(r'^\s*(\w+)\s*=', src, re.M)))
print('#pragma once\n#include <cmath>\n#include <cstdint>')
print("inline double power2(double x){return x*x;} inline double power4(double x){return power2(x*x);}")
print('struct Params { double ' + ','.join(fields) + '; };')
print('constexpr int NP =', len(fields), ';')
print('static uint64_t evaluations;')
print('inline void model(double t, const double *x, const Params &params, double *f, double *o) {')
print('    ++evaluations; constexpr double pi=M_PI, Inf=INFINITY;')
print('    double ' + ','.join(variables) + ';')
for line in src.splitlines():
    s = line.strip().replace('mod(', 'fmod(').replace('1/12','1.0/12')
    s = re.sub(r'x\((\d+)\)',lambda m: 'x[%d]'%(int(m[1])-1),s)
    s = re.sub(r'(\w+)\^(2|4)', r'power\2(\1)', s)
    s = re.sub(r'(\([^()]+\))\^gamma', r'pow(\1,gamma)', s)
    assert '^' not in s
    if s.startswith('elseif'):
        s = '} else if (' + s[6:] + ') {'
    elif s.startswith('if'):
        s = 'if (' + s[2:] + ') {'
    elif s == 'else':
        s = '} else {'
    elif s == 'end':
        s = '}'
    print('    '+s)
for arr, names in [('f','eq1 eq2 eq3 eq4 dLsc_LV dLsc_SEP dLsc_RV dV_LV dV_RV dV_SA dV_SV dV_PA dV_PV dV_LA dV_RA'),
                   ('o','P_LV P_RV P_SA P_PA P_LA P_RA V_LV V_RV QIN_LV QOUT_LV QIN_RV QOUT_RV sigma_LV sigma_SEP sigma_RV P_Peri')]:
    for i, name in enumerate(names.split()):
        print(f'    {arr}[{i}] = {name};')
print('}')
Path('fields.txt').write_text(' '.join(fields))
