sed -i 's/scenario_dose = np.ascontiguousarray(beams.transpose(1, 0, 2))/scenario_dose = beams.transpose(1, 0, 2).copy(order="C")/' WeightOptimisation/Optimisation.py
find . -type f
