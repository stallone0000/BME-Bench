from scipy.signal import butter,sosfiltfilt


def recover(solver, field, r, lead, state):
    v = solver.initialize_parameters(r,field).reshape(-1,6)
    return sosfiltfilt(butter(4,40,fs=250,output='sos'),v,axis=0).reshape(len(r),250,2,3)
