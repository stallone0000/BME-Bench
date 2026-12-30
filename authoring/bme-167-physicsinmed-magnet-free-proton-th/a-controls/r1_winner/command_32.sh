sed -i 's/residual -= weight \* matrix\[old\]/residual -= np.float32(weight) * matrix[old]/; s/residual += best_weight \* matrix\[best\]/residual += np.float32(best_weight) * matrix[best]/' WeightOptimisation/Optimisation.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 smoke.py
