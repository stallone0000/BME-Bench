from pathlib import Path
p=Path('trial-tests/phantom_sim.py')
s=Path('tests-round2/phantom_sim.py').read_text()
s=s.replace('        self.off_origin_w = (self.off_origin_mm * self.scene_scale).astype(np.float64)','''        self.off_origin_w = (self.off_origin_mm * self.scene_scale).astype(np.float64)
        self.origin_tensor = torch.tensor(self.off_origin_w, device=self.device, dtype=torch.float64)
        self.graphs = {}''')
s=s.replace('torch.tensor(self.off_origin_w, device=pts.device, dtype=dtype)','self.origin_tensor.to(dtype)').replace('torch.tensor(self.off_origin_w, device=self.device, dtype=torch.float32)','self.origin_tensor.float()')
s=s.replace('    def inverse_warp(','''    def _volume_kernel(self, name, points):
        """Replay fixed-shape operations within one subject, without caching values.

        The returned scratch buffers are consumed before the next call to
        the same kernel. Newton stopping and all sampling remain eager.
        """
        def evaluate(x):
            if name == "modes":
                return self._spatial_modes_and_grads(x, dtype=torch.float32)
            return self.reference_attenuation(x)

        if not points.is_cuda or torch.is_grad_enabled():
            return evaluate(points)
        key = (name, points.shape, points.dtype)
        if key not in self.graphs:
            static = torch.empty_like(points)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = evaluate(static)
            self.graphs[key] = graph, static, out
        graph, static, out = self.graphs[key]
        static.copy_(points)
        graph.replay()
        return out

    def inverse_warp(''')
for v in ['x_tgt','x0']:
    s=s.replace(f'self._spatial_modes_and_grads({v}, dtype=torch.float32)',f'self._volume_kernel("modes", {v})')
s=s.replace('self.reference_attenuation(x0) / det','self._volume_kernel("attenuation", x0) / det')
p.write_text(s)
