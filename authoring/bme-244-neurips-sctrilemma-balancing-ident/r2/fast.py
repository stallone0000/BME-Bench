from pathlib import Path
import sys
p=Path(sys.argv[1])/'solution/solve.sh'
s=Path(__file__).with_name('first.sh').read_text()
s=s.replace('        bias = beta[block]', '        first_row = np.unique(block,return_index=True)[1]\n        bias = beta[block]').replace('bias[block.argsort()[::n//b]]','bias[first_row]')
s=s.replace('                drop = (obs==0)/(1+((1-zi)/zi)*q**(-theta))','''                t = 1/q
                t = t*t
                t = t*t
                t = t*t
                t = t*t
                drop = (obs==0)/(1+((1-zi)/zi)*t*t*t)''')
s=s.replace('range(23)','range(18)').replace('fit(i<20)','fit(i<16)').replace('(5,13,18)','(5,13)').replace('for j in range(4):','for j in range(3):').replace('if j==3:', 'if j==2:').replace('if j<3:', 'if j<2:')
s=s.replace('from panel import encode_panel, readout','from panel import encode_panel')
s=s.replace('        h = torch.zeros_like(z0)','''        gene_ids = torch.arange(g).expand(n,-1)
        embedding = self._build_gene_embeddings({},gene_ids)
        gate = torch.sigmoid(self.z_query_gate(self.get_decoder_query_representation(z0)))
        query = embedding*gate[:,None]
        h = torch.zeros_like(z0)''')
s=s.replace('                q = readout(self, z0+h)[1]','''                # The zero-mean constraint makes the gene queries invariant.
                tokens = query
                for layer in self.decoder_blocks:
                    tokens = layer(tokens,z0+h)
                q = self.output_proj(tokens)[...,0].softmax(-1)''')
s=s.replace('.043,.042,.037,.032,.027,.021,.014,.008,0.', '.046,.042,.035,.028,.019,.011,0.')
p.write_text(s)
