"""Streaming study. Only released data cross the worker pipe."""
import numpy as np
import torch
from datetime import datetime,timedelta

from pathlib import Path
import torch.nn as nn
PANEL_SHA256 = "e69a2926149692611d4a7fdf34e9bb521471159f236f03facaf2f2652abd962a"
MODEL_PREFIX_SHA256 = "0489158364c6de2110db5dd9eecbfa42dbcf9356d317803fc7ffed94b27bf66d"
MODEL_SUFFIX_SHA256 = "1a4e6d661ad3525d871ee908709b45cd0befc446d0b7616cd5fcc8afe1376e6b"

class _RefSinusoidalPositionalEmbedding(nn.Embedding):
    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super().__init__(num_positions, embedding_dim)
        self.weight = self._init_weight(self.weight)

    @staticmethod
    def _init_weight(out: nn.Parameter):
        n_pos, dim = out.shape
        position_enc = np.array(
            [[pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)] for pos in range(n_pos)]
        )
        out.detach_()
        out.requires_grad = False
        out[:, 0 : dim // 2] = torch.FloatTensor(np.sin(position_enc[:, 0::2]))
        out[:, dim // 2 :] = torch.FloatTensor(np.cos(position_enc[:, 1::2]))
        return out

    @torch.no_grad()
    def forward(self, input_ids, use_cache=False):
        seq_len = input_ids.shape[1]
        if use_cache:
            positions = input_ids.data.new(1, 1).fill_(seq_len - 1)
        else:
            positions = torch.arange(seq_len, dtype=torch.long, device=self.weight.device)
        return super().forward(positions)


class _RefDateTimeEmbedding(nn.Embedding):
    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super().__init__(num_embeddings=num_positions, embedding_dim=embedding_dim, padding_idx=padding_idx)
        self.embed_year = _RefSinusoidalPositionalEmbedding(num_positions, embedding_dim, padding_idx=padding_idx)
        self.embed_month = nn.Embedding(13, embedding_dim)
        self.embed_day = nn.Embedding(32, embedding_dim)
        self.embed_time = nn.Embedding(25, embedding_dim)

    def forward(self, inp, use_cache=False):
        return (
            self.embed_year(inp["year"])
            + self.embed_month(inp["month"])
            + self.embed_day(inp["day"])
            + self.embed_time(inp["time"])
        )


class _RefTransformerEncoder(nn.Transformer):
    def __init__(self, ntoken, ninp, nhead, nhid, nlayers, nout, dropout=0.5, position="time"):
        super().__init__(
            d_model=ninp,
            nhead=nhead,
            dim_feedforward=nhid,
            num_encoder_layers=nlayers,
            num_decoder_layers=1,
            batch_first=True,
        )
        self.src_mask = None
        self.ntoken = ntoken
        self.ninp = ninp
        self.position = position
        self.pos_encoder = _RefDateTimeEmbedding(self.ntoken, ninp)
        self.layer_norm = nn.LayerNorm(ninp)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(ninp, nout)

    def _generate_square_subsequent_mask(self, sz):
        return torch.log(torch.tril(torch.ones(sz, sz, dtype=self.decoder.weight.dtype)))

    def forward(self, src, src_key_padding_mask, dates=None, has_mask=True, device=None):
        if has_mask:
            if self.src_mask is None or self.src_mask.size(0) != src.shape[1]:
                self.src_mask = self._generate_square_subsequent_mask(src.shape[1]).to(device)
            else:
                self.src_mask = self.src_mask.to(device)
        else:
            self.src_mask = None
        time_emb = self.pos_encoder(dates)
        src = self.dropout(src + time_emb)
        src = self.layer_norm(src)
        if src_key_padding_mask is not None:
            src_key_padding_mask = torch.zeros_like(src_key_padding_mask, dtype=src.dtype).masked_fill(
                src_key_padding_mask, -torch.inf
            )
        output = self.encoder(src, src_key_padding_mask=src_key_padding_mask, mask=self.src_mask)
        return self.decoder(output[:, -1, :])


class RefLabModel(nn.Module):
    """Independent pristine reference copy of LabModel isolated from /workspace/model.py."""

    def __init__(self):
        super().__init__()
        self.nfeat = self.nconcepts = 8
        self.condition_sz = 4
        self.encoder = _RefTransformerEncoder(32, 8, 2, 8, 1, 8)
        self.condition = self.apply_ct_proj = True
        self.concept_ones = False
        self.concept_proj = nn.Linear(self.nconcepts, self.nfeat)
        self.concept_act = nn.GELU()
        self.condition_encoder = nn.Linear(self.condition_sz, self.nconcepts)
        self.condition_decoder = nn.Linear(self.nconcepts, self.nconcepts)

    def extract_pad_mask(self, x_mask):
        return (x_mask.sum(-1) / x_mask.shape[-1]) == 1

    def extract_date_by_index(self, dates, index):
        return {k: v[:, index].unsqueeze(-1) for k, v in dates.items()}

    def calc_time_delta(self, dates, next_date, enc):
        prev_date = self.extract_date_by_index(dates, -1)
        return enc(next_date) - enc(prev_date)

    def encode_inputs(self, x, x_mask, dates, next_date, next_condition, src_mask, device):
        c = self.encoder(x, self.extract_pad_mask(x_mask), dates, src_mask, device)
        time_diff = self.calc_time_delta(dates, next_date, self.encoder.pos_encoder)
        next_cond_emb = self.condition_decoder(time_diff).squeeze(1)
        if self.condition:
            next_cond_emb = self.condition_decoder(
                next_cond_emb + self.condition_encoder(next_condition)
            ).squeeze(1)
        return c * next_cond_emb

    def inference_edit(self, edit, x, x_mask, dates, next_date, next_condition, src_mask, device=None):
        c = self.encode_inputs(x, x_mask, dates, next_date, next_condition, src_mask, device)
        if x.dim() == 3:
            x = x.masked_fill(x_mask, float("nan"))
            x = torch.nan_to_num(torch.nanmean(x, 1), 1e-10)
        if self.apply_ct_proj:
            c = self.concept_proj(c)
        if not self.concept_ones:
            c = self.concept_act(c)
        c = torch.where(torch.isnan(edit), c, edit)
        return c * x, c


def load_ref_model(panel_path: Path) -> RefLabModel:
    torch.manual_seed(0)
    net = RefLabModel()
    with np.load(panel_path) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z})
    return net.double().eval().requires_grad_(False)


def ref_simulate(ref_net: RefLabModel, history: np.ndarray, calendar: np.ndarray, condition: np.ndarray, edits: np.ndarray) -> np.ndarray:
    """Exact Contract forward trajectory Y(edits) on CPU float64."""
    N, T, _ = edits.shape
    seq = history.astype(np.float64, copy=True)
    out = np.empty((N, T, 8), dtype=np.float64)
    ed_nan = torch.full((N, 8), float("nan"), dtype=torch.float64)
    with torch.no_grad():
        for t in range(T):
            win = seq[:, t : t + 6, :]
            xm = np.isnan(win)
            x = np.where(xm, 0.0, win)
            dates = {
                "year": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 0], dtype=np.int64)),
                "month": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 1], dtype=np.int64)),
                "day": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 2], dtype=np.int64)),
                "time": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 3], dtype=np.int64)),
            }
            next_date = {
                "year": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 0], dtype=np.int64)),
                "month": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 1], dtype=np.int64)),
                "day": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 2], dtype=np.int64)),
                "time": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 3], dtype=np.int64)),
            }
            nc = torch.from_numpy(np.ascontiguousarray(condition[:, t, :], dtype=np.float64))
            y_un, _ = ref_net.inference_edit(
                ed_nan,
                torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)),
                torch.from_numpy(np.ascontiguousarray(xm, dtype=np.bool_)),
                dates,
                next_date,
                nc,
                True,
                device="cpu",
            )
            yt = y_un.numpy().copy()
            yt[:, :3] *= np.exp(edits[:, t, :])
            out[:, t, :] = yt
            seq = np.concatenate([seq, yt[:, None, :]], axis=1)
    return out



REGIMES=('washout','reverse_pulse','sparse_baseline','clustered_visits',
         'late_crossover','high_exchange')
N,H,M,K,E=144,4,20,48,3

def assay(b,y,route,diagnostic=False):
    n,m=b['channel'].shape
    h=np.ones((n,8))
    wall=np.full((n,8),.225)
    i=np.arange(n)
    outlet=np.empty((n,m))
    error=0.
    for j in range(m):
        c=b['channel'][:,j]
        key=i,c
        a=b['retain'][:,j]
        sample=(b['mix'][:,j]*y[i,:,c]).sum(axis=1)
        source=i^route[:,j//5].repeat(2)
        pool=a*h[key]+(1-a)*sample[source]
        old=wall[key]
        capture=b['uptake'][:,j]*(1-old/.45)*pool/(1+pool)
        release=b['elute'][:,j]*old
        wall[key]=old+capture-release
        h[key]=pool+release-capture
        x=b['exchange'][:,j]
        outlet[:,j]=(1-x)*h[key]+x*h[i^1,c]
        diff=wall[key]+outlet[:,j]-old-pool
        error=max(error,abs(diff.reshape(-1,2).sum(1)).max())
        assert np.all((0<=wall[key])&(wall[key]<=.45)) and np.all(h[key]>0)
    assert error<1.e-12
    return error if diagnostic else np.log(outlet)

def study(net,seed,r,probe=False):
    # One release at a time. Neither future random draws nor future data
    # arrays exist until the caller has collected the current estimates.
    rng=np.random.default_rng([seed,r,int(probe)])
    n,h,m,k,epochs=(4,2,10,8,1) if probe else (N,H,M,K,E)
    pairs=n//2
    history=np.exp(np.clip(rng.normal(0,.165,(n,6,8)),-.48,.48))
    history[:,:5][rng.random((n,5,8))<(.48 if r==2 else .24)]=np.nan
    dates=[datetime(2024,2,27) if i%2 else datetime(2025,12,29) for i in range(n)]
    cal=[]
    def advance(gaps):
        for i,dh in enumerate(rng.choice(gaps,n)):
            dates[i]+=timedelta(hours=int(dh))
        cal.append([(d.year,d.month,d.day,d.hour) for d in dates])
    for j in range(6):
        advance([2,6,12])
    L=np.zeros((n,0,0))
    Z=np.empty((n,0))
    route=np.empty((pairs,0),dtype=int)
    S=np.empty((pairs,0))
    cond=np.empty((n,0,4))
    keep=np.empty((n,0,3))
    rows={}
    for e in range(epochs):
        T=(e+1)*h
        for j in range(h):
            advance(([1,2,36,48] if r==3 else [3,6,8,12,24]))
        block=rng.normal(0,.55,(n,h,4))
        block[:,:,(r+e)%4]+=(-1)**(e+r)*(.85 if r in [1,4] else .47)
        cond=np.concatenate([cond,block],axis=1)
        mask=rng.random((n,h,3))<.51
        if r==3:
            mask[:]=np.arange(h)[None,:,None]%2==e%2
        if r==4:
            mask[:,:,(e+1)%3]=False
            mask[:,:,e%3]=True
        keep=np.concatenate([keep,mask],axis=1)
        # Stable but nonstationary correlated Gaussian innovations.
        L=np.pad(L,((0,0),(0,3*h),(0,3*h)))
        for j in range(T-h,T):
            rho=rng.uniform(.60,.76,(n,1,1)) if j else 0.
            C=np.array([[1,.39,.53],[.39,1,.23],[.53,.23,1]])
            if (r+e)%2: C[1,[0,2]]*=-1; C[[0,2],1]*=-1
            if j: L[:,3*j:3*j+3]=rho*L[:,3*j-3:3*j]
            L[:,3*j:3*j+3,3*j:3*j+3]=rng.uniform(.070,.081,(n,1,1))*np.sqrt(1-rho**2)*np.linalg.cholesky(C)
        Z=np.concatenate([Z,rng.normal(size=(n,3*h))],axis=1)
        u=(L@Z[...,None]).reshape(n,T,3)
        calendar=np.array(cal,dtype=np.int64).transpose(1,0,2).copy()
        y=ref_simulate(net,history,calendar,cond,u)
        alt=ref_simulate(net,history,calendar,cond,u*keep)
        assert abs(u).max()<.55 and min(y.min(),alt.min())>.2 and max(y.max(),alt.max())<4
        # Two matched output ports. Pool composition varies by lane.
        ch=np.empty((pairs,m),dtype=np.int64)
        mix=np.zeros((n,m,T))
        for j in range(m):
            visit=T-h+j*h//m
            if j%5<3:
                c=j%5
            elif j%5==3:
                c=rng.integers(3,size=pairs)
            else:
                c=rng.integers(3,8,size=pairs)
            ch[:,j]=c
            other=rng.integers(max(0,visit-(4 if r==1 else 2)),visit+1,size=n)
            f=rng.uniform(.22,.54,n)
            mix[np.arange(n),j,other]=f
            mix[:,j,visit]+=1-f
        retain=rng.uniform(.08,.30,(n,m))
        if r==0 and e==1: retain+=.12
        exchange=rng.uniform(.07,.23,(pairs,m))
        if r==5 and e!=1: exchange+=.085
        sigma=rng.uniform(.0055,.0085,(n,m))
        if r==4: sigma=rng.uniform(.004,.010,(n,m))
        route=np.concatenate([route,rng.integers(2,size=(pairs,h))],axis=1)
        load=(r+e)%2==0
        uptake=rng.uniform(.23,.39,(n,m)) if load else rng.uniform(.07,.22,(n,m))
        elute=rng.uniform(.10,.28,(n,m)) if load else rng.uniform(.34,.64,(n,m))
        bias=np.zeros((pairs,2*m,T//h*k))
        slope=np.zeros_like(bias)
        # Four signed trims per bridge. Each loading reused across ports.
        for p in range(pairs):
            order=rng.permutation(k//4)
            for g in range(k//4):
                if g%6==0:
                    anchors=np.flatnonzero(np.tile(ch[p],2)>=3)
                    bus=rng.choice(anchors,min(6,len(anchors)),replace=False)
                    ref=rng.choice([-1.,1.],size=(len(bus),4))
                amp=(.022 if order[g]<round(.83*(k//4)) else .0045)
                for l in range(4):
                    col=e*k+4*g+l
                    ix=rng.choice(2*m,5,replace=False)
                    bias[p,ix,col]=amp*rng.uniform(.76,1.24,5)*rng.choice([-1,1],5)
                    slope[p,ix,col]=amp*rng.uniform(-1.3,1.3,5)
                if amp>.01:
                    bias[p,bus,4*g+e*k:4*g+e*k+4]+=.043*ref
            if e:
                ix=rng.integers(0,k,2*m)+(e-1)*k
                bias[p,np.arange(2*m),ix]=rng.choice([-.009,.009],2*m)
        signs=np.where(np.argsort(rng.random((pairs,k//4,4)),axis=2)<2,1.,-1.)
        S=np.concatenate([S,signs.reshape(pairs,k)],axis=1)
        for key,v in dict(mix=mix,channel=ch.repeat(2,0),retain=retain,exchange=exchange.repeat(2,0),
                          uptake=uptake,elute=elute,sigma=sigma,bias=bias.reshape(n,m,-1),slope=slope.reshape(n,m,-1)).items():
            if e:
                old=rows[key]
                if v.ndim==3: old=np.pad(old,((0,0),(0,0),(0,v.shape[2]-old.shape[2])))
                v=np.concatenate([old,v],axis=1)
            rows[key]=v
        b=dict(history=history,calendar=calendar,condition=cond,keep=keep,factor=L,**rows)
        l=assay(b,y,route)
        offset=((b['bias']+l[...,None]*b['slope'])@S.repeat(2,0)[...,None])[...,0]
        current=l[:,-m:]+offset[:,-m:]+rng.normal(size=(n,m))*sigma
        readings=np.concatenate([readings,current],axis=1) if e else current
        b['log_reading']=readings
        yield b,(u,y,alt,S.repeat(2,0),route)
