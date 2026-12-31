    def drive(self, desired, load, excitation, sensors, preload):
        transfer = np.linalg.lstsq(excitation,sensors,rcond=None)[0]
        return desired@np.linalg.inv(transfer)
