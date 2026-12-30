import logging


import scipy.signal as scsig
import numpy as np
logger = logging.getLogger(__name__)

def butterworth_bandpass_array(signal: np.ndarray, fs: float, lowcut: float, highcut: float, degree=5, axis=0):
    f_nyq = fs / 2.0

    if lowcut is not None and f_nyq <= lowcut:
        logger.warning(f"Skipping lowpass filter: sample rate {fs} too low for cutoff rate {lowcut}")

    if lowcut is not None and highcut is not None:
        _btype = 'bandpass'
        _wn = [lowcut / f_nyq, highcut / f_nyq]
        logger.debug(f"applying bandpass with f_low={lowcut:.3f}Hz={_wn[0]:.3f}*f_nyq "
                     f"and f_high={highcut:.3f}Hz={_wn[1]:.3f}*f_nyq")
    elif lowcut is not None:
        _btype = 'highpass'
        _wn = lowcut / f_nyq
        logger.debug(f"applying highpass with f_low={lowcut:.2f}Hz={_wn:.2f}*f_nyq")
    elif highcut is not None:
        _btype = 'lowpass'
        _wn = highcut / f_nyq
        logger.debug(f"applying lowpass with f_high={highcut:.2f}Hz={_wn:.2f}*f_nyq")
    else:
        raise ValueError("At least one of lowcut and highcut must be provided.")

    sos = scsig.butter(degree, _wn, btype=_btype, analog=False, output='sos')
    return scsig.sosfiltfilt(sos, signal, axis=axis)

