
def temporal(A, V):
    # Row indices denote the arrivals of migrations. Discard the root.
    parent = A[:, 1:].argmax(0)
    child = V.argmax(1)
    a, b = child[:, parent], child[:, 1:]
    code = a * V.shape[1] + b
    path = path_matrix_dense(A, remove_self_loops=True)[1:, 1:]
    return ((code[:, :, None] == code[:, None, :]) & path.bool()).any(2).logical_and(a != b).sum(1)
