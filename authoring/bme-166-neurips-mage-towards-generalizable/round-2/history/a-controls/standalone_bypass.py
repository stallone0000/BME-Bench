"""Signal-only Wiener interpolation with exact passband and norm."""
import numpy as np


def recover(model, received, indices, side, sigma):
    y = np.nan_to_num(received[0].astype(float))
    f = np.fft.rfftfreq(800,.005)
    harmonics = np.outer(np.arange(800),f[(f>75)|(f<.5)])*(2*np.pi/200)
    stop = np.column_stack([np.cos(harmonics),np.sin(harmonics[:,1:-1])])/20
    precision = np.fft.irfft(np.fft.rfft(np.eye(800))*(1+(f/7)**2))
    for x,trace in zip(y,received[0]):
        mask = np.isnan(trace)
        q,r = np.linalg.qr(stop[mask],mode='complete')
        basis = q[:,202:]
        x[mask] = q[:,:202] @ np.linalg.solve(r[:202].T,-x@stop)
        radius = np.sqrt(max(0.,800-x@x))
        a = basis.T @ precision[mask][:,mask] @ basis
        b = basis.T @ (precision[mask]@x)
        coeff = np.linalg.solve(a,-b)
        x[mask] += basis @ (coeff*(radius/np.linalg.norm(coeff)))
    return y[None].astype(np.float32)
