    @staticmethod
    def recover(regions,context):
        from scipy.signal import butter,sosfiltfilt
        y = np.median(regions,0)
        y -= context.T @ np.linalg.lstsq(context.T,y,rcond=None)[0]
        y = sosfiltfilt(butter(3,[.7,5],fs=30,btype='bandpass',output='sos'),y)
        y = np.clip((y-y.mean())/y.std(),-4,4)
        return (y-y.mean())/y.std()
