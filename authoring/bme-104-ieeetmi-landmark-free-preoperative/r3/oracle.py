from pathlib import Path
p=Path("solution/fit.py")
s=Path("/data/shared/benchmarks/bme-bench/authoring/bme-104-ieeetmi-landmark-free-preoperative/r3/original.py").read_text().replace('if it>=8:', 'if it>=8 and len(c)>active:')
s=s.replace('    B = np.concatenate([B[:,:,:active],residual],2)\n    c = np.r_[c,np.zeros(6)]','''    global wave_sum, shift
    if int(frame['epoch']) == 0:
        wave_sum = np.zeros(3,complex)
        shift = np.zeros(3)
    if active == 22:
        B = np.concatenate([B,residual],2)
        c = np.r_[c,np.zeros(6)]
    else:
        # Once covered, only the combined surface response is observable.
        # Transport the circular mean of the three probe estimates.
        x = x + .055*np.sin(phase + np.angle(wave_sum) + shift)
        B = B[:,:,:active]''')
s=s.replace('    return s,angles','''    if active == 22:
        a,b = c[active:].reshape(2,3)
        wave_sum += (a + 1j*b)*np.exp(-1j*shift)
    shift += (2.1 + .55*np.r_[frame['load'],frame['pressure']]
              + .6*rate + .35*np.tanh(command[16:19]))
    return s,angles''')
p.write_text(s)
