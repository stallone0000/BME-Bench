from pathlib import Path
s=Path('upstream-repo/model/transformer_vae_batch.py').read_text()
s=s[:s.index('from torch_geometric')]+ '\n'+s[s.index('class MLP'):s.index('# only for ablation')]+s[s.index('class Decoder_TRANSFORMER'):s.index('class CAE')]
s=s[:s.index('        self.finallayer')] + '''        self.finallayer = nn.Sequential(
            nn.Linear(z_dim,64), nn.GELU(), nn.Linear(64,64), nn.GELU(),
            nn.Linear(64,9)
        )
''' + s[s.index('    def forward(self, z, con)'):]
s=s[:s.index('        output = self.finallayer')]+'''        return self.finallayer(output_seq).transpose(0,1), output_seq
'''
print('\n'.join(x.split('#')[0].rstrip() for x in s.splitlines() if not x.strip().startswith('#')))
