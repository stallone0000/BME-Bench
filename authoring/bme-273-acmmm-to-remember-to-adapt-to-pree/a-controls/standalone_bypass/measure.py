import numpy as np


def chrom(clip):
    # Spatially average the face. Use the conventional two chrominance
    # traces, matching their AC levels after cardiac band selection.
    x = clip[:,:8].mean(1)
    basis = np.array([[3.,-2.,0.],[1.5,1.,-1.5]])
    freq = np.fft.rfftfreq(len(x),1/30)
    traces = np.fft.rfft(x @ basis.T,axis=0)[(freq>=.65)&(freq<=3)]
    alpha = np.linalg.norm(traces[:,0])/max(np.linalg.norm(traces[:,1]),1e-9)
    color = alpha*basis[1]-basis[0]
    return color/max(color @ [.4,1.,.26],.1)


def measure(clip):
    pulse = clip[:,:8].mean(1) @ chrom(clip)
    power = abs(np.fft.rfft(pulse*np.hanning(len(pulse)),1800))**2
    return pulse, power[40:180].argmax()+40


def observations(video, memory):
    return chrom(video)
