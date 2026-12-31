def propose(evidence,student,teacher,memory):
    head = np.zeros((10,3))
    head[:8] = evidence/8
    return head * min(1.,1.98/max(np.linalg.norm(head),1e-8))
