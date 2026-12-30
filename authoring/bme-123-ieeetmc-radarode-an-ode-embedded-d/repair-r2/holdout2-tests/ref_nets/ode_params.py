import math, torch
class ODEParams:
    def __init__(self, device_name, ecg_length=216):
        self.A = torch.tensor(0.005).to(device_name)  # mV
        self.f1 = torch.tensor(0.1).to(device_name)  # mean 1
        self.f2 = torch.tensor(0.25).to(device_name)  # mean 2
        self.c1 = torch.tensor(0.01).to(device_name)  # std 1
        self.c2 = torch.tensor(0.01).to(device_name)  # std 2
        self.omega= torch.tensor(2.0 * math.pi / 1.0011).to(device_name) # the angular frequency of each cardiac cycle (one piece of ECG)
        self.h = torch.tensor(1 / ecg_length).to(device_name)
