import torch
from torch import nn

class ConvBlock(nn.Module):
    """
    Specific convolutional block followed by leakyrelu for unet.
    """
    def __init__(self, ndims, in_channels, out_channels, stride=1):
        super().__init__()
        Conv = getattr(nn, 'Conv%dd' % ndims)
        self.main = Conv(in_channels, out_channels, 3, stride, 1)
        self.activation = nn.LeakyReLU(0.2,inplace=True)
    def forward(self, x):
        out = self.main(x)
        out = self.activation(out)
        return out

class ConvLSTM3D(nn.Module):
    def __init__(self, input_channel, num_filter, b_h_w, kernel_size, stride=1, padding=1):
        super().__init__()
        self._conv = nn.Conv3d(in_channels=input_channel + num_filter,
                               out_channels=num_filter*4,
                               kernel_size=kernel_size,
                               stride=stride,
                               padding=padding)
        self._batch_size, self._state_height, self._state_width,self._state_depth = b_h_w
        self.Wci = 0.
        self.Wcf = 0.
        self.Wco = 0.
        self._input_channel = input_channel
        self._num_filter = num_filter
    def forward(self, inputs=None, states=None, seq_len=1):
        if states is None:
            c = torch.zeros_like(inputs)
            h = torch.zeros_like(inputs)
        else:
            h, c = states
        for index in range(seq_len):
            x=inputs
            cat_x = torch.cat([x, h], dim=1)
            conv_x = self._conv(cat_x)
            i, f, tmp_c, o = torch.chunk(conv_x, 4, dim=1)
            i = torch.sigmoid(i+self.Wci*c)
            f = torch.sigmoid(f+self.Wcf*c)
            c = f*c + i*torch.tanh(tmp_c)
            o = torch.sigmoid(o+self.Wco*c)
            h = o*torch.tanh(c)
        return h,c

class EncoderDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        ndims = 3
        self.enc_nf = [16, 32, 32, 32]
        self.dec_nf = [32, 32, 32, 32, 32, 16, 16]
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        input_img_channel=4
        prev_nf = 4
        self.downarm = nn.ModuleList()
        for nf in self.enc_nf:
            self.downarm.append(ConvBlock(ndims, prev_nf, nf, stride=2))
            prev_nf = nf
        enc_history = list(reversed(self.enc_nf))
        self.uparm = nn.ModuleList()
        for i, nf in enumerate(self.dec_nf[:len(self.enc_nf)]):
            channels = prev_nf + enc_history[i] if i > 0 else prev_nf
            self.uparm.append(ConvBlock(ndims, channels, nf, stride=1))
            prev_nf = nf
        prev_nf += input_img_channel
        self.extras = nn.ModuleList()
        for nf in self.dec_nf[len(self.enc_nf):]:
            self.extras.append(ConvBlock(ndims, prev_nf, nf, stride=1))
            prev_nf = nf
        self.conv_lstm=ConvLSTM3D(input_channel=32, num_filter=32, b_h_w=(1,8,8,6), kernel_size=3,)
        self.conv_lstm4=ConvLSTM3D(input_channel=32, num_filter=32, b_h_w=(1,16,16,12), kernel_size=3,)
        self.conv_lstm3=ConvLSTM3D(input_channel=32, num_filter=32, b_h_w=(1,32,32,24), kernel_size=3,)
        self.conv_lstm2=ConvLSTM3D(input_channel=16, num_filter=16, b_h_w=(1,64,64,48), kernel_size=3,)
        self.conv_lstm1=ConvLSTM3D(input_channel=4, num_filter=4, b_h_w=(1,128,128,96), kernel_size=3,)
    def forward(self, x, state_h_in,state_c_in):
        x_enc = [x]
        enc_lay_ct=0
        state_h=[]
        state_c=[]
        for layer in self.downarm:
            enc_lay_ct=enc_lay_ct+1
            if enc_lay_ct==1:
                if state_h_in is None:
                    h1,c1=self.conv_lstm1(x_enc[-1],None)
                else:
                    h1,c1=self.conv_lstm1(x_enc[-1],[state_h_in[enc_lay_ct-1],state_c_in[enc_lay_ct-1]])
                x_enc[-1]=h1
                state_h.append(h1.detach())
                state_c.append(c1.detach())
            if enc_lay_ct==2:
                if state_h_in is None:
                    h2,c2=self.conv_lstm2(x_enc[-1],None)
                else:
                    h2,c2=self.conv_lstm2(x_enc[-1],[state_h_in[enc_lay_ct-1],state_c_in[enc_lay_ct-1]])
                state_h.append(h2.detach())
                state_c.append(c2.detach())
                x_enc[-1]=h2
            if enc_lay_ct==3:
                if state_h_in is None:
                    h3,c3=self.conv_lstm3(x_enc[-1],None)
                else:
                    h3,c3=self.conv_lstm3(x_enc[-1],[state_h_in[enc_lay_ct-1],state_c_in[enc_lay_ct-1]])
                state_h.append(h3.detach())
                state_c.append(c3.detach())
                x_enc[-1]=h3
            if enc_lay_ct==4:
                if state_h_in is None:
                    h4,c4=self.conv_lstm4(x_enc[-1],None)
                else:
                    h4,c4=self.conv_lstm4(x_enc[-1],[state_h_in[enc_lay_ct-1],state_c_in[enc_lay_ct-1]])
                state_h.append(h4.detach())
                state_c.append(c4.detach())
                x_enc[-1]=h4
            x_enc.append(layer(x_enc[-1]))
        x = x_enc.pop()
        if state_h_in is None:
            h,c=self.conv_lstm(x,None)
        else:
            h,c=self.conv_lstm(x,[state_h_in[4],state_c_in[4]])
        state_h.append(h.detach())
        state_c.append(c.detach())
        x=h
        for layer in self.uparm:
            x = layer(x)
            x = self.upsample(x)
            x = torch.cat([x, x_enc.pop()], dim=1)
        for layer in self.extras:
            x = layer(x)
        return x,state_h,state_c

