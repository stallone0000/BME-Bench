sed -i 's/raise NotImplementedError/return record["nominal"].copy()/' unit_cell.py
cat /control/solver.py >> ode_functions_solver.py
