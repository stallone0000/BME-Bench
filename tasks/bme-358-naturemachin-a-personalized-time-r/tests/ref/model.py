import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, out_dim, fc_dim, n_fc,
                 weight_norm=False, activation='relu', normalize_mlp=True):
        super(MLP, self).__init__()
        linear = nn.Linear
        if activation == 'lrelu':
            actvn = nn.LeakyReLU(0.2,True)
        else:
            actvn = nn.ReLU(True)

        self.input_dim = input_dim
        self.model = []

        if normalize_mlp:
            self.model += [PixelNorm()]

        self.model += [linear(input_dim, fc_dim),
                       actvn]
        if normalize_mlp:
            self.model += [PixelNorm()]

        for i in range(n_fc - 2):
            self.model += [linear(fc_dim, fc_dim),
                           actvn]
            if normalize_mlp:
                self.model += [PixelNorm()]

        self.model += [linear(fc_dim, out_dim)]

        if normalize_mlp:
            self.model += [PixelNorm()]

        self.model = nn.Sequential(*self.model)

    def forward(self, input):
        out = self.model(input)
        return out

class PixelNorm(nn.Module):
    def __init__(self, num_channels=None):
        super().__init__()

    def forward(self, input):
        return input / torch.sqrt(torch.mean(input ** 2, dim=1, keepdim=True) + 1e-5)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=60):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class Decoder_TRANSFORMER(nn.Module):
    def __init__(self,  dim_in=3, points=10000, seq_len=50,
                 c_dim=16, z_dim=32, ff_size=1024, num_layers=4, num_heads=4, dropout=0.1,
                 ablation=None, activation="gelu"):
        super().__init__()


        self.njoints = points
        self.nfeats = dim_in
        self.num_frames = seq_len
        self.num_classes = c_dim

        self.latent_dim = z_dim

        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        self.ablation = ablation

        self.activation = activation

        self.input_feats = self.njoints * self.nfeats
        self.use_bias = True


        self.ztimelinear = nn.Linear(self.latent_dim + self.num_classes, self.latent_dim)
        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)



        seqTransDecoderLayer = nn.TransformerDecoderLayer(d_model=self.latent_dim,
                                                          nhead=self.num_heads,
                                                          dim_feedforward=self.ff_size,
                                                          dropout=self.dropout,
                                                          activation=activation)
        self.seqTransDecoder = nn.TransformerDecoder(seqTransDecoderLayer,
                                                     num_layers=self.num_layers)

        self.finallayer = nn.Sequential(
            nn.Linear(z_dim,64), nn.GELU(), nn.Linear(64,64), nn.GELU(),
            nn.Linear(64,9)
        )
    def forward(self, z, con):
        latent_dim = z.shape[1]
        bs = con.shape[0]
        nframes = self.num_frames
        njoints, nfeats = self.njoints, self.nfeats


        z = torch.cat((z, con), axis=1)
        z = self.ztimelinear(z)
        z = z[None]

        timequeries = torch.zeros(nframes, bs, latent_dim, device=z.device)
        timequeries = self.sequence_pos_encoder(timequeries)

        output_seq = self.seqTransDecoder(tgt=timequeries, memory=z)

        return self.finallayer(output_seq).transpose(0,1), output_seq

T, R, A = 24, 8, 16
N = R*A+2

def surface():
    # Apex to base. Each component has its own closed, outward winding.
    phi = np.repeat(np.arange(1,R+1)*np.pi/(R+1),A)
    angle = np.tile(np.arange(A)*2*np.pi/A,R)
    h = np.r_[-1., -np.cos(phi), 1.]
    rho = np.r_[0., np.sin(phi), 0.]*(1+.18*h)
    theta = np.r_[0.,angle,0.]
    faces = []
    for j in range(A):
        a, b = 1+j, 1+(j+1)%A
        faces.append((0,b,a))
        for i in range(R-1):
            faces.extend([(a,b,b+A),(a,b+A,a+A)])
            a,b=a+A,b+A
        faces.append((a,b,N-1))
    f=np.asarray(faces)
    return h,rho,theta,np.stack([f,f+N])

def basis():
    h,r,angle,_=surface()
    x,y=r*np.cos(angle),r*np.sin(angle)
    o=x*0
    def mode(inner,outer):
        return np.concatenate([np.stack(v,1) for v in (inner,outer)])
    common=lambda *args: mode(args,args)
    radial=(x,y,o)
    axial=(o,o,h)
    template=mode((27*x,25*y,45*h),(35*x,33*y,52*h))
    return np.stack([template,common(*radial)*2, common(*axial)*3,
                     mode((o,o,o),radial)*2, common(x,-y,o)*2,
                     mode(radial,(o,o,o))*7,mode((o,o,o),radial)*4,
                     common(o,o,h+1)*3, common(-y*h,x*h,o)*4,
                     common(-y,x,o)*2]).astype('f')

class CAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = MLP(5,8,32,2)
        self.decoder = Decoder_TRANSFORMER(points=2*N,seq_len=T,c_dim=8,z_dim=16,
                                           ff_size=48,num_layers=2,num_heads=4,dropout=0.)
        self.register_buffer('modes',torch.from_numpy(basis()))
        self.register_buffer('origin',torch.tensor([58.,.5,75.,170.]))
        self.register_buffer('scale',torch.tensor([18.,.5,24.,17.]))

    def generate_one(self,z,con):
        c=(con-self.origin)/self.scale
        con=self.mapping(torch.cat([c,torch.ones_like(c[:,:1])],1))
        coeff,hidden=self.decoder(F.pad(z,(0,9)),con)
        return self.modes[0]+(coeff @ self.modes[1:].flatten(1)).view(-1,T,2*N,3), hidden

    def recover(self, c, y):
        return infer(self, c, y)

def load():
    from pathlib import Path
    net=CAE()
    with np.load(Path(__file__).with_name('atlas.npz'),allow_pickle=False) as weights:
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    return net.eval().requires_grad_(False)

# === INVERSE ===
def infer(net,c,y):
    raise NotImplementedError('complete the inverse model')
