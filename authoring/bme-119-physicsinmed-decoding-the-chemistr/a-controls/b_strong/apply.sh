cat /control/solver.py >> ode_functions_solver.py
sed -i '/^class UnitCell:/,$d' unit_cell.py
cat /control/fit.py >> unit_cell.py
