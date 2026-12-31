def propose(evidence, student, teacher, memory):
    a = np.r_[np.tile([.4,1.,.26],8),np.zeros(6)]
    v = np.linalg.solve(evidence + .75*np.eye(30), a)
    return (v / (a @ v)).reshape(10,3)
