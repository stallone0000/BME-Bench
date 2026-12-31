"""Modified CPU inference block with calibrated projections and a real diagonal scan."""
import numpy as np


def selective_scan_ref(u, delta, A):
    # B,D,L layout and a singleton state. Unit DC response.
    batch, dim, length = u.shape
    x = np.zeros((batch, dim, 1))
    ys = []
    deltaA = np.exp(np.einsum('bdl,dn->bdln', delta, A))
    deltaB_u = (1-deltaA)*u[..., None]
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(x[..., 0])
    return np.stack(ys, axis=2)


class SpectralLayer:
    def __call__(self, x):
        x_fre = np.fft.fft(x, axis=1, norm='ortho')
        f = np.fft.fftfreq(x.shape[1], 1/30)
        # Regional common mode and quadrature correction
        common = x_fre.mean(axis=2, keepdims=True)
        x_fre = 0.8*x_fre + 0.2*common
        r = (-1/(1+(f/.48)**4) + .08*np.exp(-((abs(f)-3)/2)**2))[None,:,None]
        i = (.15*np.sin(2*np.pi*f/30))[None,:,None]
        x_real = x_fre.real*r - x_fre.imag*i
        x_imag = x_fre.imag*r + x_fre.real*i
        x_fre = x_real + 1j*x_imag
        return np.fft.ifft(x_fre, axis=1, norm="ortho").real


class Block:
    mlp = SpectralLayer()

    def attn(self, tokens):
        u, gate = np.split(tokens.transpose(0, 2, 1), 2, axis=1)
        y = selective_scan_ref(u, .15+1.6*gate, -np.ones((u.shape[1], 1)))
        return (y-u).transpose(0, 2, 1)

    def forward(self, x):
        B, D, C = x.shape
        # Parallel histories start one quarter apart.
        path = 3
        segment = 2**(path-1)
        tt = D // segment
        x_r = np.tile(x, (segment,1,1))
        x_o = x_r.copy()
        for i in range(1,segment):
            x_o[i*B:(i+1)*B,:D-i*tt,:] = x_r[i*B:(i+1)*B,i*tt:,:]
        x_o = self.attn(x_o)
        for i in range(1,segment):
            for j in range(i):
                x_o[0:B, tt*i: tt*(i+1) , :] = x_o[0:B, tt*i: tt*(i+1) , :] + x_o[B*(j+1):B*(j+2), tt*(i-j-1): tt*(i-j) , :]
            x_o[0:B, tt*i: tt*(i+1) , :] = x_o[0:B, tt*i: tt*(i+1) , :] / (i+1)
        x = x[:, :, :C//2] + .75*x_o[0:B]
        x = x + self.mlp(x)
        return x


def process(data, confidence):
    return Block().forward(np.concatenate([data, confidence], axis=1)[None])[0].copy()


# --- editable extension ---
"""Native-rate prediction head for the regional temporal block."""
import numpy as np


def predict(channels):
    # Return simultaneous signed blood volume and instantaneous rate.
    raise NotImplementedError
